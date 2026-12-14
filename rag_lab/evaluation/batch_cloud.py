"""Google Cloud Batch prediction job transport and keyed staging."""
import json
import re

import requests

from rag_lab.llms.cloud import block_legacy_paid_cloud, cloud_session
from rag_lab.llms.gpt_adapter import InferenceError


class BatchSubmissionRejected(InferenceError):
    """The provider explicitly rejected creation of the job."""


class BatchCloud:
    def __init__(self, project, location, staging, *, http=None):
        self.project = project
        self.staging = staging
        prefix = '' if location == 'global' else f'{location}-'
        self.api = f'https://{prefix}aiplatform.googleapis.com/v1'
        self.parent = f'projects/{project}/locations/{location}'
        self.http = http

    def _response(self, response):
        if not response.ok:
            raise ValueError(f'Cloud Batch API returned HTTP {response.status_code}; check job status and IAM')
        return response.json()

    def submit(self, specification):
        if self.http is None:
            block_legacy_paid_cloud()
        try:
            response = self.http.post(f'{self.api}/{self.parent}/batchPredictionJobs', json=specification, timeout=(20, 60))
        except requests.RequestException:
            raise InferenceError('Batch submission was interrupted; reconcile the saved job before resubmitting',
                                 code='ambiguous_batch_submit') from None
        if response.status_code in (400, 401, 403, 404, 422, 429):
            raise BatchSubmissionRejected(f'Cloud Batch rejected the request with HTTP {response.status_code}',
                                         code='batch_submit_rejected', status=response.status_code)
        return self._response(response)

    def status(self, name):
        parts = name.split('/')
        parent = self.parent.split('/')
        if (len(parts) != 6 or parts[0] != 'projects' or parts[2:4] != parent[2:4]
                or parts[4] != 'batchPredictionJobs' or not parts[5].isdigit()
                or (parts[1] != parent[1] and not parts[1].isdigit())):
            raise ValueError('Batch job name must belong to the configured project and location')
        # A returned resource name can use the project's number. Resolve the
        # job through the configured project even when an operator adopts it.
        path = f'{self.parent}/batchPredictionJobs/{parts[-1]}'
        http = self.http if self.http is not None else cloud_session(self.project)
        return self._response(http.get(f'{self.api}/{path}', timeout=(20, 60)))


class BigQueryStaging:
    def __init__(self, project, dataset, *, client=None):
        if not re.fullmatch(r'[A-Za-z0-9_]+', dataset):
            raise ValueError('Use a dataset ID in the Cloud benchmark project')
        from google.cloud import bigquery

        self.bigquery = bigquery
        self.client = client or bigquery.Client(project=project)
        self.prefix = f'{project}.{dataset}'

    def spec(self, job_id):
        return ({'instancesFormat': 'bigquery', 'bigquerySource': {'inputUri': f'bq://{self.prefix}.rag_in_{job_id}'}},
                {'predictionsFormat': 'bigquery', 'bigqueryDestination': {'outputUri': f'bq://{self.prefix}.rag_out_{job_id}'}})

    def stage(self, job_id, requests):
        from google.api_core.exceptions import Conflict

        table = f'{self.prefix}.rag_in_{job_id}'
        schema = [self.bigquery.SchemaField('row_id', 'STRING', mode='REQUIRED'),
                  self.bigquery.SchemaField('request_sha256', 'STRING', mode='REQUIRED'),
                  self.bigquery.SchemaField('request', 'JSON', mode='REQUIRED')]
        config = self.bigquery.LoadJobConfig(schema=schema, write_disposition='WRITE_EMPTY')
        load_id = 'rag_batch_' + job_id
        location = self.client.get_dataset(self.prefix).location
        try:
            # BigQuery native JSON fields are sent as JSON values through load jobs.
            job = self.client.load_table_from_json(requests, table, job_config=config,
                                                   job_id=load_id, location=location)
        except Conflict:
            job = self.client.get_job(load_id, location=location)
        job.result()
        if str(job.destination) != table:
            raise ValueError('Existing BigQuery staging job targets a different table')

    def results(self, job, job_id):
        destination = (job.get('outputInfo') or {}).get('bigqueryOutputTable')
        table = destination or f'{self.prefix}.rag_out_{job_id}'
        for row in self.client.list_rows(table.removeprefix('bq://')):
            record = dict(row)
            if not record.get('row_id') or not record.get('request_sha256'):
                raise ValueError('BigQuery Batch results lack the staged row ID or request digest')
            yield record


class StorageStaging:
    def __init__(self, project, bucket, *, client=None):
        if not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{1,220}[a-z0-9]', bucket):
            raise ValueError('Use a bucket name without gs:// or a path')
        from google.cloud import storage

        self.client = client or storage.Client(project=project)
        self.bucket = bucket

    def spec(self, job_id):
        uri = f'gs://{self.bucket}/rag-benchmark/{job_id}'
        return ({'instancesFormat': 'jsonl', 'gcsSource': {'uris': [uri + '/input.jsonl']}},
                {'predictionsFormat': 'jsonl', 'gcsDestination': {'outputUriPrefix': uri + '/outputs/'}})

    def stage(self, job_id, requests):
        from google.api_core.exceptions import PreconditionFailed

        payload = ''.join(json.dumps({'request': row['request']}, ensure_ascii=False) + '\n' for row in requests)
        blob = self.client.bucket(self.bucket).blob(f'rag-benchmark/{job_id}/input.jsonl')
        try:
            blob.upload_from_string(payload, content_type='application/jsonl', if_generation_match=0)
        except PreconditionFailed:
            if blob.download_as_text() != payload:
                raise ValueError('Existing Batch staging file differs from prepared input') from None

    def results(self, job, job_id):
        directory = (job.get('outputInfo') or {}).get('gcsOutputDirectory')
        expected = f'gs://{self.bucket}/rag-benchmark/{job_id}/outputs/'
        if not directory or not (directory == expected.rstrip('/') or directory.startswith(expected)):
            raise ValueError('Missing verified Cloud Storage result directory')
        prefix = directory.removeprefix(f'gs://{self.bucket}/').rstrip('/') + '/'
        blobs = [blob for blob in self.client.list_blobs(self.bucket, prefix=prefix) if blob.name.endswith('.jsonl')]
        if not blobs:
            raise ValueError('No JSONL files in the Cloud Batch result directory')
        for blob in blobs:
            for line in blob.download_as_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    yield {**row, 'row_id': storage_row_id(row.get('request'))}


def storage_request_payload(request):
    for content in request.get('contents') or []:
        for part in content.get('parts') or []:
            if not part.get('text'):
                continue
            try:
                payload = json.loads(part['text'])
            except (ValueError, TypeError):
                continue
            if isinstance(payload, dict) and payload.get('benchmark_row_id'):
                return payload
    return None


def storage_row_id(request):
    """Recover the ID from echoed text even if Google omits request labels."""
    request = request or {}
    label = (request.get('labels') or {}).get('rag_row')
    payload = storage_request_payload(request)
    if payload:
        row_id = payload['benchmark_row_id']
        if label and row_id != label:
            raise ValueError('Cloud Storage Batch result has inconsistent row IDs')
        return row_id
    return label
