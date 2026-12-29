"""
api/v2/resources/features/exports/router.py

Router for feature export creation endpoints.

URL pattern: POST /domains/{domain_id}/features/{feature_id}/exports/{format}

Lifecycle endpoints (list, get, patch, delete) are at /v2/exports/.
"""

import uuid
from datetime import datetime, timedelta
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    HTTPException,
    Request,
    Response,
    status,
)

from api.db.documents import get_document_async, set_document_async
from api.dependencies import VerifiedDomain
from api.quota import QUOTA_429_RESPONSE, enforce_create_quotas, register_dispatch
from api.resources.exports.schema import (
    Export,
    ExportFeatureRequest,
    FeatureExportFormat,
    FeatureExportSource,
)
from api.resources.features.cache import InvalidFeatureParquet, get_feature_metadata
from api.resources.features.exports.examples import (
    CREATE_FEATURE_EXPORT_OPENAPI_EXAMPLES,
)
from api.schema import JobStatus
from api.tasks import create_http_task_async
from lib.config import (
    EXPORTER_QUEUE,
    EXPORTER_SERVICE,
    EXPORTS_COLLECTION,
    FEATURES_COLLECTION,
)

router = APIRouter()


@router.post(
    "/{format}",
    response_model=Export,
    status_code=status.HTTP_201_CREATED,
    summary="Export a feature",
    responses=QUOTA_429_RESPONSE,
)
async def create_feature_export(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    domain: VerifiedDomain,
    feature_id: str,
    format: FeatureExportFormat,
    body: Annotated[
        ExportFeatureRequest,
        Body(openapi_examples=CREATE_FEATURE_EXPORT_OPENAPI_EXAMPLES),
    ],
):
    """Export a feature to the specified format.

    Supported formats:

    - `parquet`: the feature as GeoParquet, zipped.
    - `geopackage`: a GeoPackage (`.gpkg`) file.
    - `geodatabase`: an Esri file geodatabase (`.gdb`), zipped. Integer
      columns are 64-bit, which ArcGIS Pro 3.2 or later can read.
    - `shapefile`: a Shapefile, zipped. The format limits column names to 10
      characters, so longer names are shortened.

    The feature must belong to this domain and have status `completed`.

    Returns an Export resource with status `pending`. Poll
    `GET /exports/{export_id}` until status is `completed` to get the
    signed download URL.
    """
    owner_id = request.state.id
    domain_id = domain["id"]

    await enforce_create_quotas(EXPORTS_COLLECTION, request)

    await get_document_async(
        FEATURES_COLLECTION,
        feature_id,
        owner_id=owner_id,
        domain_id=domain_id,
        document_status="completed",
    )

    try:
        await get_feature_metadata(domain_id, feature_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Feature data not found in storage. Re-create the feature to export it."
            ),
        ) from exc
    except InvalidFeatureParquet as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Feature data is malformed: {exc}",
        ) from exc

    source = FeatureExportSource(name=format, feature_id=feature_id)

    export_id = uuid.uuid4().hex
    request_time = datetime.now()

    export_data = {
        "id": export_id,
        "domain_id": domain_id,
        "name": body.name,
        "description": body.description,
        "status": JobStatus.pending.value,
        "progress": None,
        "created_on": request_time,
        "modified_on": request_time,
        "source": source.model_dump(mode="json"),
        "signed_url": None,
        "expiration_days": body.expiration_days,
        "expires_on": request_time + timedelta(days=body.expiration_days),
        "error": None,
        "tags": body.tags,
        "owner_id": owner_id,
    }

    await set_document_async(EXPORTS_COLLECTION, export_id, export_data)
    await create_http_task_async(EXPORTER_QUEUE, EXPORTER_SERVICE, export_id)
    register_dispatch(request, response, background_tasks)

    return Export(**export_data)
