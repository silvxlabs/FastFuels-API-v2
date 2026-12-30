"""Core schema models for the Grid resource."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    model_serializer,
    model_validator,
)

from api.resources.attribution import Attribution
from api.resources.band_metadata import BAND_QUANTITIES_SCHEMA
from api.resources.grids.alignment import (
    GridAlignmentDomainTarget,
    GridAlignmentSpecification,
)
from api.resources.grids.modification_models import GridModification
from api.resources.modifications import parse_modification_coordinates
from api.schema import JobError, JobProgress, JobStatus, PaginatedResponse
from lib.band_quantities import BAND_KEY_PATTERN, BAND_QUANTITIES, check_band_key

CHUNK_SHAPE = [512, 512]


def validate_no_duplicates(values: list) -> list:
    """Raise ValueError if a list contains duplicate entries."""
    seen = set()
    duplicates = set()
    for v in values:
        if v in seen:
            duplicates.add(v)
        seen.add(v)
    if duplicates:
        sorted_dupes = sorted(str(d) for d in duplicates)
        raise ValueError(f"Duplicate values are not allowed: {', '.join(sorted_dupes)}")
    return values


class TileMetadata(BaseModel):
    """Post-processing metadata about source tiles fetched during grid creation."""

    tiles: list[str]
    tile_source: str | None = None
    tile_count: int
    native_crs: str | None = None
    acquisition_dates: list[str] | None = None


class BandType(StrEnum):
    """Type of band data."""

    continuous = "continuous"
    categorical = "categorical"


def _check_band_key(key: str) -> str:
    check_band_key(key)
    return key


BandKey = Annotated[
    str,
    AfterValidator(_check_band_key),
    Field(
        description=(
            "Band key `<quantity>` or `<quantity>.<label>`, e.g. `fbfm`, "
            "`fuel_load.1hr`, `fuel_moisture.live.shrub`. The quantity sets the "
            "band's type and unit: "
            + ", ".join(
                f"`{name}` ({q.type}{', ' + q.unit if q.unit else ''})"
                for name, q in BAND_QUANTITIES.items()
            )
            + ". The label is lowercase letters, digits and underscores."
        ),
        json_schema_extra={"pattern": BAND_KEY_PATTERN},
    ),
]
"""A band key a client names (upload bands, compose outputs)."""


class ContinuousBandSummary(BaseModel):
    type: Literal["continuous"]
    count: int  # non-nodata cells
    nodata_count: int
    min: float | None  # None when count == 0
    max: float | None
    mean: float | None
    std: float | None


class CategoricalBandSummary(BaseModel):
    type: Literal["categorical"]
    count: int
    nodata_count: int
    unique_count: int


BandSummary = Annotated[
    ContinuousBandSummary | CategoricalBandSummary,
    Field(discriminator="type"),
]


class GridSortField(StrEnum):
    """Fields available for sorting grid list results."""

    created_on = "created_on"
    modified_on = "modified_on"
    name = "name"


class Band(BaseModel):
    """A single band in a grid."""

    model_config = ConfigDict(json_schema_extra=BAND_QUANTITIES_SCHEMA)

    key: str = Field(..., description="Dot-notation key (e.g., 'fuel_load.1hr')")
    name: str | None = Field(
        None,
        description="Human-readable display name for the band (e.g. 'TreeMap ID', '1-hour Fuel Load').",
        examples=["TreeMap ID", "1-hour Fuel Load", "Canopy Bulk Density"],
    )
    description: str | None = Field(
        None,
        description=(
            "Longer-form description of what the band represents and how to "
            "interpret its values."
        ),
    )
    type: BandType
    unit: str | None = Field(
        None,
        description=(
            "Physical unit of the band's pixel values, in UDUNITS-2-conformant "
            "ASCII form with `**` for exponents (e.g. `kg/m**3`, `1/m`, `%`). "
            "`None` for categorical/identifier bands."
        ),
        examples=["kg/m**3", "1/m", "%", "m"],
    )
    index: int
    nodata: int | float | None = Field(
        None,
        description=(
            "Value marking missing pixels in this band; pixels equal to it "
            "carry no data and should be excluded from analysis. `null` when "
            "the band has no missing pixels, or when they are represented as "
            "floating-point NaN."
        ),
        examples=[32767, -9999, None],
    )
    summary: BandSummary | None = None


class Georeference(BaseModel):
    """Spatial reference for a 2D grid.

    Uses rasterio/GDAL conventions:
    - transform: Affine coefficients [a, b, c, d, e, f] where:
        x = a * col + b * row + c
        y = d * col + e * row + f
      For north-up images: a = pixel_width, e = -pixel_height, b = d = 0
    - shape: (height, width) in pixels
    """

    crs: str = Field(..., description="e.g., 'EPSG:32610'")
    transform: tuple[float, float, float, float, float, float] = Field(
        ..., description="Affine transform [a, b, c, d, e, f]"
    )
    shape: tuple[int, int] = Field(..., description="(height, width)")


class Georeference3D(Georeference):
    """Spatial reference for a 3D grid."""

    shape: tuple[int, int, int] = Field(..., description="(z, height, width)")
    z_resolution: float
    z_origin: float


class Chunks(BaseModel):
    """Chunk layout for a grid."""

    shape: tuple[int, int] | tuple[int, int, int] = Field(
        ...,
        description=(
            "Size of a single chunk. 2D grids: (y, x). 3D grids: (z, y, x). "
            "Edge chunks may be smaller."
        ),
    )
    count: int | None = Field(
        default=None,
        description="Total number of chunks in the grid.",
    )
    count_by_axis: dict[str, int] | None = Field(
        default=None,
        description=(
            "Number of chunks along each axis. Keys are 'y','x' for 2D grids "
            "and 'z','y','x' for 3D grids."
        ),
    )


class CreateGridRequestBase(BaseModel):
    """Base fields for grid creation requests.

    Note: domain_id comes from the URL path parameter, not the request body.
    Grids are always created at native resolution. To change resolution,
    use the explicit /grids/resample endpoint after creation. See grids.md for
    design rationale.
    """

    name: str = Field("", max_length=255)
    description: str = Field("", max_length=2000)
    tags: list[str] = Field(default_factory=list, max_length=50)
    modifications: list[GridModification] = Field(
        default_factory=list,
        description=(
            "Rules applied to the grid after it is built from its source. Each "
            "rule has a list of `conditions` (ANDed together) and a list of "
            "`actions` (applied where the conditions match). Conditions can be "
            "attribute-based (compare a band value) or spatial (test cell "
            "location against a geometry). Spatial conditions come in two "
            "variants discriminated by `source`: `geometry` (inline GeoJSON) "
            "or `feature` (reference a persisted Feature resource — road, "
            "water, layerset — in the same domain by `feature_id`). Both "
            "spatial variants accept `buffer_m` (meters, applied in the "
            "domain's projected CRS) to widen the geometry, and `target` "
            "(`centroid` or `cell`) to choose which part of the cell is "
            "tested. Actions modify band values via `replace`, `multiply`, "
            "`divide`, `add`, or `subtract`. A rule with an empty `conditions` "
            "list applies its actions to the whole grid. See the "
            "`GridModification` schema for the full field reference and worked "
            "examples."
        ),
    )


class CreateSourceGridRequestBase(CreateGridRequestBase):
    """Base for raster-backed source grid creation requests.

    Adds the optional `extent_buffer_cells` field and the `alignment`
    discriminated union shared by every endpoint that fetches data from
    an external raster (LANDFIRE, PIM, CHM, 3DEP).
    """

    extent_buffer_cells: int = Field(
        0,
        ge=0,
        le=10,
        description=(
            "Number of result-grid cells included as a buffer around the "
            "domain extent in the stored grid. The buffer is measured after "
            "the source raster is projected into the domain CRS, so a cell "
            "means one cell in the returned grid rather than one source "
            "raster cell. Provides context for later operations (resample, "
            "reproject, focal filters, derivative calculations) that are "
            "sensitive to edges. Default 0 adds no buffer. Maximum: 10 cells."
        ),
    )

    alignment: GridAlignmentSpecification = Field(
        default_factory=GridAlignmentDomainTarget,
        description=(
            'Per-fetch alignment target. Default `target="domain"` anchors '
            "output cells to the domain origin so cross-source composition "
            'works by construction. `target="native"` preserves the source '
            'pixel anchor. `target="grid"` aligns to an existing grid by id.'
        ),
    )


class UpdateGridRequestBody(BaseModel):
    """Request body for updating grid metadata."""

    name: str | None = Field(None, max_length=255)
    description: str | None = Field(None, max_length=2000)
    tags: list[str] | None = Field(None, max_length=50)


class Grid(BaseModel):
    """The Grid resource.

    When status is "pending" or "running", georeference will be null.
    The backend populates georeference after successfully fetching data,
    at which point status transitions to "completed".

    When status is "failed", the error field contains details about what
    went wrong and suggestions for the user. The full traceback is stored
    in Firestore but not exposed in API responses.
    """

    id: str
    domain_id: str
    name: str = ""
    description: str = ""
    status: JobStatus
    progress: JobProgress | None = Field(
        default=None,
        description="Progress info when status is 'running'. Null otherwise.",
    )
    created_on: datetime | None = None
    modified_on: datetime | None = None
    checksum: str | None = Field(
        default=None,
        description=(
            "Version marker for this grid's content. It changes each time the "
            "grid is rebuilt and is unaffected by metadata-only edits (name, "
            "description, tags). A resource derived from this grid stores the "
            "checksum it was built from; comparing that stored value against "
            "this field reveals whether this grid has changed since. May be null "
            "for grids created before checksums were introduced."
        ),
    )

    # Source and lineage (validated by source-specific routers)
    source: dict = Field(
        description=(
            "How this grid was made. `name` says what made it, for example "
            "`landfire` or `voxelize`. The other fields are the inputs and settings."
        ),
    )
    modifications: list[GridModification] = Field(default_factory=list)

    # Data specification - bands known at creation, georeference set by backend
    bands: list[Band]
    georeference: Georeference | Georeference3D | None = Field(
        default=None,
        description="Spatial reference. Null until backend completes data fetch.",
    )

    # Error information (populated when status is "failed")
    error: JobError | None = Field(
        default=None,
        description="Error details if status is 'failed'. Traceback stored but not exposed.",
    )

    # Storage
    chunks: Chunks | None = Field(
        default=None,
        description=(
            "Chunk layout. Null until the grid finishes processing. "
            "Use chunks.count to know how many chunks are available to fetch."
        ),
    )

    # User organization
    tags: list[str] = Field(default_factory=list)

    attributions: list[Attribution] = Field(
        default_factory=list,
        description=(
            "Licenses and citations for the third-party data this grid was "
            "built from, added when it finishes processing. Reproduce each "
            "`citation` wherever you use or share the data. Empty if none are "
            "recorded."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _parse_modification_coordinates(cls, data: Any) -> Any:
        """Decode stringified inline-geometry coordinates loaded from Firestore.

        Inline-geometry modification conditions are stored with their
        ``coordinates`` JSON-encoded (Firestore rejects nested arrays). This
        runs before validation so GET / list / create responses return proper
        nested-list GeoJSON. Also decodes ``source.operations`` for compose
        grids, whose operation conditions are stored the same way.
        Idempotent: API-request data (already nested lists) passes through
        unchanged.
        """
        if isinstance(data, dict):
            if isinstance(data.get("modifications"), list):
                parse_modification_coordinates(data["modifications"])
            source = data.get("source")
            if isinstance(source, dict) and isinstance(source.get("operations"), list):
                parse_modification_coordinates(source["operations"])
        return data


class ListGridsResponse(PaginatedResponse):
    """Paginated response for listing grids."""

    grids: list[Grid]


class GridDataArrayFormat(StrEnum):
    dense = "dense"
    sparse = "sparse"


class GridDataOrder(StrEnum):
    C = "C"
    F = "F"


class GridDataChunkMetadata(BaseModel):
    index: int
    shape: tuple[int, int] | tuple[int, int, int]
    offset: tuple[int, int] | tuple[int, int, int]
    transform: tuple[float, float, float, float, float, float]
    z_origin: float | None = None
    z_resolution: float | None = None

    @model_serializer(mode="wrap")
    def _drop_z_fields_for_2d(self, handler) -> dict[str, Any]:
        """Omit `z_origin` / `z_resolution` for a 2D chunk, which has no z axis.

        The data routes used to get this from `response_model_exclude_none=True`,
        but that drops *every* null in the response — including a sparse read's
        null `fill_value`, which a client needs to see to tell a null fill from
        a field the API failed to send (issue #487). Carrying the rule here
        keeps it to the two fields it was meant for.
        """
        data = handler(self)
        if self.z_origin is None:
            data.pop("z_origin", None)
        if self.z_resolution is None:
            data.pop("z_resolution", None)
        return data


class DenseGridData(BaseModel):
    format: Literal["dense"]
    values: list[float | int | None] = Field(
        description=(
            "Flat list of every cell in the chunk. `null` marks a cell with no "
            "data — a float band stores those as NaN, which JSON cannot "
            "represent."
        )
    )


class SparseGridData(BaseModel):
    format: Literal["sparse"]
    fill_value: float | int | None = Field(
        description=(
            "The band's fill value; cells holding it are omitted from "
            "`indices`. `null` when the fill is nodata (a float band's NaN) or "
            "the band declares none."
        )
    )
    indices: list[int]
    values: list[float | int | None] = Field(
        description=(
            "Values of the cells named by `indices`. `null` marks a cell with "
            "no data, which only arises when the band declares no fill value "
            "and so every cell is listed."
        )
    )


class GridDataResponse(BaseModel):
    shape: list[int]
    order: Literal["C", "F"]
    metadata: GridDataChunkMetadata
    data: DenseGridData | SparseGridData = Field(discriminator="format")
