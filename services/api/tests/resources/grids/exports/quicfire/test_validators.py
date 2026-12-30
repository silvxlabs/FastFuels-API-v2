"""
Unit tests for the QUIC-Fire validator helpers.

Every helper in `validators.py` takes plain dicts (or a Pydantic request)
and raises `HTTPException(422)` on failure — no Firestore, no async — so
each can be exercised with hand-built fixtures here. The Firestore loading
layer (`_load_all_grids`) and the live-router behavior of the orchestrator
live in `test_router.py`.
"""

import pytest
from api.resources.grids.exports.alignment import domain_crs_string
from api.resources.grids.exports.quicfire import validators
from api.resources.grids.exports.quicfire.schema import (
    FieldSource,
    QuicfireExportRequest,
)
from api.resources.grids.exports.quicfire.validators import (
    _ROLE_CONTRACT,
    _build_fire_grid,
    _check_3d_role_vertical,
    _check_lfmc_canopy,
    _check_role_alignment,
    _check_role_contract,
    _iter_roles,
    _make_source,
    validate_quicfire_request,
)
from fastapi import HTTPException

# Canonical fire-grid lattice used by every helper test below.
_CRS = "EPSG:32611"
_DX = 2.0
_DZ = 1.0
_NX = 100
_NY = 50
_NZ = 10
_ORIGIN_X = 720226.0
_ORIGIN_Y = 5190646.0
_FIRE_TRANSFORM = [_DX, 0.0, _ORIGIN_X, 0.0, -_DX, _ORIGIN_Y]
_FIRE_GRID = {
    "nx": _NX,
    "ny": _NY,
    "nz": _NZ,
    "dx": _DX,
    "dy": _DX,
    "dz": _DZ,
    "transform": _FIRE_TRANSFORM,
    "z_origin": 0.0,
    "crs": _CRS,
}


def _grid_doc(
    *,
    shape: tuple[int, ...],
    transform: list[float] = _FIRE_TRANSFORM,
    crs: str | None = _CRS,
    z_resolution: float | None = None,
    z_origin: float | None = None,
    bands: list[dict] | None = None,
) -> dict:
    """Hand-build a Firestore-shaped grid doc for the helpers to consume."""
    geo: dict = {"shape": list(shape), "transform": list(transform), "crs": crs}
    if z_resolution is not None:
        geo["z_resolution"] = z_resolution
    if z_origin is not None:
        geo["z_origin"] = z_origin
    return {"georeference": geo, "bands": bands or []}


def _canopy_doc(**overrides) -> dict:
    defaults = {
        "shape": (_NZ, _NY, _NX),
        "transform": _FIRE_TRANSFORM,
        "z_resolution": _DZ,
        "z_origin": 0.0,
        "bands": [
            {
                "key": "bulk_density.foliage.live",
                "type": "continuous",
                "unit": "kg/m**3",
                "index": 0,
            },
            {
                "key": "fuel_moisture.live",
                "type": "continuous",
                "unit": "%",
                "index": 1,
            },
            {"key": "savr.foliage", "type": "continuous", "unit": "1/m", "index": 2},
        ],
    }
    return _grid_doc(**(defaults | overrides))


def _surface_doc(**overrides) -> dict:
    defaults = {
        "shape": (_NY, _NX),
        "transform": _FIRE_TRANSFORM,
        "bands": [
            {
                "key": "fuel_load.1hr",
                "type": "continuous",
                "unit": "kg/m**2",
                "index": 0,
            },
            {"key": "fuel_depth", "type": "continuous", "unit": "m", "index": 1},
            {"key": "savr.1hr", "type": "continuous", "unit": "1/m", "index": 2},
        ],
    }
    return _grid_doc(**(defaults | overrides))


def _minimal_request(alignment_override: dict | None = None) -> QuicfireExportRequest:
    kwargs = {
        "canopy_bulk_density": FieldSource(
            grid_id="canopy", band="bulk_density.foliage.live"
        ),
        "canopy_moisture": FieldSource(grid_id="canopy", band="fuel_moisture.live"),
        "surface_fuel_load": FieldSource(grid_id="surface", band="fuel_load.1hr"),
        "surface_fuel_depth": FieldSource(grid_id="surface", band="fuel_depth"),
        "surface_moisture": FieldSource(grid_id="surface", band="fuel_moisture.1hr"),
    }
    if alignment_override is not None:
        kwargs["alignment"] = alignment_override
    return QuicfireExportRequest(**kwargs)


class TestIterRoles:
    def test_required_only(self):
        roles = _iter_roles(_minimal_request())
        names = [n for n, _ in roles]
        assert names == [
            "canopy_bulk_density",
            "canopy_moisture",
            "surface_fuel_load",
            "surface_fuel_depth",
            "surface_moisture",
        ]

    def test_with_topography(self):
        req = QuicfireExportRequest(
            **{
                "canopy_bulk_density": FieldSource(
                    grid_id="c", band="bulk_density.foliage.live"
                ),
                "canopy_moisture": FieldSource(grid_id="c", band="fuel_moisture.live"),
                "surface_fuel_load": FieldSource(grid_id="s", band="fuel_load.1hr"),
                "surface_fuel_depth": FieldSource(grid_id="s", band="fuel_depth"),
                "surface_moisture": FieldSource(grid_id="m", band="fuel_moisture.1hr"),
                "topography": FieldSource(grid_id="t", band="elevation"),
            }
        )
        names = [n for n, _ in _iter_roles(req)]
        assert "topography" in names
        assert len(names) == 6


class TestDomainCrsString:
    def test_from_geojson_dict(self):
        assert (
            domain_crs_string({"crs": {"type": "name", "properties": {"name": _CRS}}})
            == _CRS
        )

    def test_from_string(self):
        assert domain_crs_string({"crs": _CRS}) == _CRS

    def test_missing(self):
        assert domain_crs_string({}) is None


class TestCheckRoleContract:
    def test_valid(self):
        # Should not raise.
        _check_role_contract(
            _canopy_doc(),
            FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
            "canopy_bulk_density",
        )

    def test_missing_band(self):
        doc = _canopy_doc(
            bands=[
                {"key": "other", "type": "continuous", "unit": "kg/m**3", "index": 0}
            ]
        )
        with pytest.raises(HTTPException) as exc:
            _check_role_contract(
                doc,
                FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
                "canopy_bulk_density",
            )
        assert exc.value.status_code == 422

    def test_wrong_unit(self):
        doc = _canopy_doc(
            bands=[
                {
                    "key": "bulk_density.foliage.live",
                    "type": "continuous",
                    "unit": "kg/m**2",
                    "index": 0,
                }
            ]
        )
        with pytest.raises(HTTPException) as exc:
            _check_role_contract(
                doc,
                FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
                "canopy_bulk_density",
            )
        assert exc.value.status_code == 422

    def test_wrong_dimensionality(self):
        # 2D doc with the canopy band — canopy_bulk_density expects 3D.
        doc = _grid_doc(
            shape=(_NY, _NX),
            bands=[
                {
                    "key": "bulk_density.foliage.live",
                    "type": "continuous",
                    "unit": "kg/m**3",
                    "index": 0,
                }
            ],
        )
        with pytest.raises(HTTPException) as exc:
            _check_role_contract(
                doc,
                FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
                "canopy_bulk_density",
            )
        assert exc.value.status_code == 422


class TestBuildFireGridDomainTarget:
    def test_padded_domain_clean_lattice(self):
        domain = {
            "bbox": [
                _ORIGIN_X,
                _ORIGIN_Y - _NY * _DX,
                _ORIGIN_X + _NX * _DX,
                _ORIGIN_Y,
            ],
            "crs": {"type": "name", "properties": {"name": _CRS}},
        }
        req = _minimal_request()
        fg = _build_fire_grid(req, domain, _canopy_doc()["georeference"], None)
        assert fg["nx"] == _NX
        assert fg["ny"] == _NY
        assert fg["nz"] == _NZ
        assert fg["dx"] == _DX
        assert fg["dy"] == _DX
        assert fg["dz"] == _DZ
        assert fg["transform"][2] == pytest.approx(_ORIGIN_X)
        assert fg["transform"][5] == pytest.approx(_ORIGIN_Y)
        assert fg["crs"] == _CRS

    def test_unpadded_bbox_pads_via_ceil(self):
        # Bbox extends 1.94 m past a clean 2 m corner — width should ceil up.
        domain = {
            "bbox": [
                _ORIGIN_X,
                _ORIGIN_Y - _NY * _DX,
                _ORIGIN_X + _NX * _DX + 1.94,
                _ORIGIN_Y,
            ],
            "crs": {"type": "name", "properties": {"name": _CRS}},
        }
        fg = _build_fire_grid(
            _minimal_request(), domain, _canopy_doc()["georeference"], None
        )
        assert fg["nx"] == _NX + 1  # ceil of 1.94 m extra at dx=2 m
        assert fg["ny"] == _NY

    def test_custom_dx(self):
        domain = {
            "bbox": [_ORIGIN_X, _ORIGIN_Y - 80, _ORIGIN_X + 80, _ORIGIN_Y],
            "crs": {"type": "name", "properties": {"name": _CRS}},
        }
        req = _minimal_request(
            alignment_override={"target": "domain", "dx": 4, "dy": 4, "dz": 0.5}
        )
        fg = _build_fire_grid(req, domain, _canopy_doc()["georeference"], None)
        assert fg["dx"] == 4.0
        assert fg["dy"] == 4.0
        assert fg["dz"] == 0.5  # dz is taken from alignment, not the canopy
        assert fg["nx"] == 20  # 80 / 4
        assert fg["ny"] == 20

    def test_dz_taken_from_alignment_not_canopy(self):
        # Canopy voxelized at 1 m vertical, but the request asks for 0.5 m.
        # The fire grid's dz must reflect the *request*, so the downstream
        # vertical check can catch the mismatch (rather than silently adopting
        # the canopy's z_resolution as it used to).
        domain = {
            "bbox": [_ORIGIN_X, _ORIGIN_Y - 80, _ORIGIN_X + 80, _ORIGIN_Y],
            "crs": {"type": "name", "properties": {"name": _CRS}},
        }
        req = _minimal_request(
            alignment_override={"target": "domain", "dx": 2, "dy": 2, "dz": 0.5}
        )
        fg = _build_fire_grid(req, domain, _canopy_doc()["georeference"], None)
        assert fg["dz"] == 0.5


class TestBuildFireGridGridTarget:
    def test_uses_referenced_grid_lattice(self):
        # Alignment grid sits offset from anything the Domain bbox would
        # produce; the fire grid should match it verbatim.
        ref_origin_x = 700000.0
        ref_origin_y = 5000000.0
        ref_transform = [_DX, 0.0, ref_origin_x, 0.0, -_DX, ref_origin_y]
        ref_doc = _grid_doc(shape=(33, 77), transform=ref_transform, crs="EPSG:32612")
        domain = {"bbox": [0.0, 0.0, 0.0, 0.0], "crs": {"properties": {"name": _CRS}}}
        req = _minimal_request(
            alignment_override={"target": "grid", "grid_id": "master"}
        )

        fg = _build_fire_grid(req, domain, _canopy_doc()["georeference"], ref_doc)
        assert fg["nx"] == 77
        assert fg["ny"] == 33
        assert fg["dx"] == _DX
        assert fg["crs"] == "EPSG:32612"
        assert fg["transform"][2] == pytest.approx(ref_origin_x)
        assert fg["transform"][5] == pytest.approx(ref_origin_y)
        # Vertical still from canopy.
        assert fg["nz"] == _NZ
        assert fg["dz"] == _DZ

    def test_missing_georeference_rejected(self):
        bad_doc = {"georeference": None}
        domain = {"bbox": [0, 0, 0, 0], "crs": {"properties": {"name": _CRS}}}
        req = _minimal_request(
            alignment_override={"target": "grid", "grid_id": "master"}
        )
        with pytest.raises(HTTPException) as exc:
            _build_fire_grid(req, domain, _canopy_doc()["georeference"], bad_doc)
        assert exc.value.status_code == 422


class TestCheckRoleAlignment:
    @pytest.fixture
    def fire_grid(self):
        return dict(_FIRE_GRID)

    def test_exact_match_passes(self, fire_grid):
        _check_role_alignment(
            _surface_doc(),
            FieldSource(grid_id="surface", band="fuel_load.1hr"),
            "surface_fuel_load",
            fire_grid,
        )

    def test_oversized_role_passes(self, fire_grid):
        # Role grid extends one cell west, north, east, south of fire grid.
        oversized_transform = [_DX, 0.0, _ORIGIN_X - _DX, 0.0, -_DX, _ORIGIN_Y + _DX]
        doc = _surface_doc(shape=(_NY + 2, _NX + 2), transform=oversized_transform)
        _check_role_alignment(
            doc,
            FieldSource(grid_id="surface", band="fuel_load.1hr"),
            "surface_fuel_load",
            fire_grid,
        )

    def test_crs_mismatch_rejected(self, fire_grid):
        doc = _surface_doc(crs="EPSG:4326")
        with pytest.raises(HTTPException) as exc:
            _check_role_alignment(
                doc,
                FieldSource(grid_id="surface", band="fuel_load.1hr"),
                "surface_fuel_load",
                fire_grid,
            )
        assert exc.value.status_code == 422
        assert "CRS" in exc.value.detail

    def test_equivalent_crs_spellings_pass(self, fire_grid):
        # Grid georeference is stored as an EPSG string; the fire grid inherits
        # its CRS from the domain, which is stored in OGC URN form. These are
        # the same CRS and must not trip the mismatch guard (regression).
        fire_grid["crs"] = "urn:ogc:def:crs:EPSG::32611"
        doc = _surface_doc(crs="EPSG:32611")
        _check_role_alignment(
            doc,
            FieldSource(grid_id="surface", band="fuel_load.1hr"),
            "surface_fuel_load",
            fire_grid,
        )

    def test_cell_size_mismatch_rejected(self, fire_grid):
        doc = _surface_doc(transform=[30.0, 0.0, _ORIGIN_X, 0.0, -30.0, _ORIGIN_Y])
        with pytest.raises(HTTPException) as exc:
            _check_role_alignment(
                doc,
                FieldSource(grid_id="surface", band="fuel_load.1hr"),
                "surface_fuel_load",
                fire_grid,
            )
        assert exc.value.status_code == 422
        detail = exc.value.detail
        # Message names both resolutions and offers a copy-pasteable fix.
        assert "resolution mismatch" in detail
        assert "30.0 m" in detail  # the grid's resolution
        assert "2.0 m" in detail  # the fire-grid resolution
        assert '"alignment": {"dx": 30.0, "dy": 30.0}' in detail

    def test_off_lattice_origin_rejected(self, fire_grid):
        # Shifted by 0.5 m — half a cell. Not on the 2 m lattice.
        doc = _surface_doc(transform=[_DX, 0.0, _ORIGIN_X + 0.5, 0.0, -_DX, _ORIGIN_Y])
        with pytest.raises(HTTPException) as exc:
            _check_role_alignment(
                doc,
                FieldSource(grid_id="surface", band="fuel_load.1hr"),
                "surface_fuel_load",
                fire_grid,
            )
        assert exc.value.status_code == 422
        assert "lattice" in exc.value.detail

    def test_undersized_coverage_rejected(self, fire_grid):
        # Lattice-aligned but only covers half the fire grid.
        doc = _surface_doc(shape=(_NY // 2, _NX // 2))
        with pytest.raises(HTTPException) as exc:
            _check_role_alignment(
                doc,
                FieldSource(grid_id="surface", band="fuel_load.1hr"),
                "surface_fuel_load",
                fire_grid,
            )
        assert exc.value.status_code == 422
        assert "cover" in exc.value.detail


class TestCheck3dRoleVertical:
    @pytest.fixture
    def fire_grid(self):
        return dict(_FIRE_GRID)

    def test_2d_role_is_noop(self, fire_grid):
        _check_3d_role_vertical(
            _surface_doc(),
            FieldSource(grid_id="surface", band="fuel_load.1hr"),
            "surface_fuel_load",
            fire_grid,
        )

    def test_matching_z_passes(self, fire_grid):
        _check_3d_role_vertical(
            _canopy_doc(),
            FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
            "canopy_bulk_density",
            fire_grid,
        )

    def test_nz_mismatch_rejected(self, fire_grid):
        doc = _canopy_doc(shape=(_NZ + 5, _NY, _NX))
        with pytest.raises(HTTPException) as exc:
            _check_3d_role_vertical(
                doc,
                FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
                "canopy_bulk_density",
                fire_grid,
            )
        assert exc.value.status_code == 422

    def test_dz_mismatch_rejected(self, fire_grid):
        doc = _canopy_doc(z_resolution=0.5)
        with pytest.raises(HTTPException) as exc:
            _check_3d_role_vertical(
                doc,
                FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
                "canopy_bulk_density",
                fire_grid,
            )
        assert exc.value.status_code == 422
        detail = exc.value.detail
        # Message names both resolutions and offers a copy-pasteable fix.
        assert "vertical resolution mismatch" in detail
        assert "0.5 m" in detail  # the grid's z_resolution
        assert "1.0 m" in detail  # the fire-grid dz
        assert '"alignment": {"dz": 0.5}' in detail

    def test_honors_alignment_dz_end_to_end(self):
        # The core #377 fix: alignment.dz is now read into the fire grid AND
        # validated against the tree grid. dz=0.5 request + a 1 m tree grid
        # must be rejected (previously the dz was silently ignored).
        domain = {
            "bbox": [
                _ORIGIN_X,
                _ORIGIN_Y - _NY * _DX,
                _ORIGIN_X + _NX * _DX,
                _ORIGIN_Y,
            ],
            "crs": {"type": "name", "properties": {"name": _CRS}},
        }
        req = _minimal_request(
            alignment_override={"target": "domain", "dx": _DX, "dy": _DX, "dz": 0.5}
        )
        canopy = _canopy_doc(z_resolution=1.0)
        fg = _build_fire_grid(req, domain, canopy["georeference"], None)
        assert fg["dz"] == 0.5
        with pytest.raises(HTTPException) as exc:
            _check_3d_role_vertical(
                canopy,
                FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
                "canopy_bulk_density",
                fg,
            )
        assert exc.value.status_code == 422

    def test_matching_alignment_dz_passes_end_to_end(self):
        # dz=0.5 request + a 0.5 m tree grid: honored and consistent, no error.
        domain = {
            "bbox": [
                _ORIGIN_X,
                _ORIGIN_Y - _NY * _DX,
                _ORIGIN_X + _NX * _DX,
                _ORIGIN_Y,
            ],
            "crs": {"type": "name", "properties": {"name": _CRS}},
        }
        req = _minimal_request(
            alignment_override={"target": "domain", "dx": _DX, "dy": _DX, "dz": 0.5}
        )
        canopy = _canopy_doc(z_resolution=0.5)
        fg = _build_fire_grid(req, domain, canopy["georeference"], None)
        assert fg["dz"] == 0.5
        # Should not raise.
        _check_3d_role_vertical(
            canopy,
            FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
            "canopy_bulk_density",
            fg,
        )

    def test_z_origin_mismatch_rejected(self, fire_grid):
        doc = _canopy_doc(z_origin=2.0)
        with pytest.raises(HTTPException) as exc:
            _check_3d_role_vertical(
                doc,
                FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
                "canopy_bulk_density",
                fire_grid,
            )
        assert exc.value.status_code == 422


class TestCheckLfmcCanopy:
    """Live fuel moisture must come from the canopy grid it is exported with."""

    @staticmethod
    def _check(density: dict, moisture_source: dict | None):
        """Check a moisture grid `moist` against the density grid `canopy`."""
        request = _minimal_request()
        request.canopy_moisture = FieldSource(
            grid_id="moist", band="fuel_moisture.live"
        )
        moisture = _canopy_doc()
        if moisture_source is not None:
            moisture["source"] = moisture_source
        _check_lfmc_canopy(request, {"canopy": density, "moist": moisture})

    @staticmethod
    def _lfmc_source(**overrides) -> dict:
        return {
            "name": "lfmc",
            "product": "canopy",
            "source_canopy_grid_id": "canopy",
            "source_canopy_grid_checksum": "abc",
        } | overrides

    def test_same_canopy_grid_passes(self):
        self._check(_canopy_doc() | {"checksum": "abc"}, self._lfmc_source())

    def test_duplicate_of_the_canopy_grid_passes(self):
        """A duplicate has another ID and the same checksum."""
        self._check(
            _canopy_doc() | {"checksum": "abc"},
            self._lfmc_source(source_canopy_grid_id="original"),
        )

    def test_other_canopy_grid_rejected(self):
        with pytest.raises(HTTPException) as exc:
            self._check(
                _canopy_doc() | {"checksum": "xyz"},
                self._lfmc_source(source_canopy_grid_id="other"),
            )
        assert exc.value.status_code == 422
        assert "grid moist was made from canopy grid other" in exc.value.detail
        assert "'canopy_bulk_density' uses grid canopy" in exc.value.detail
        assert "make a live fuel moisture grid from grid canopy" in exc.value.detail

    def test_canopy_grid_that_changed_rejected(self):
        with pytest.raises(HTTPException):
            self._check(_canopy_doc() | {"checksum": "xyz"}, self._lfmc_source())

    def test_ids_compared_when_no_checksum_was_recorded(self):
        """Grids from before checksums have none."""
        source = self._lfmc_source()
        del source["source_canopy_grid_checksum"]
        self._check(_canopy_doc(), source)
        with pytest.raises(HTTPException):
            self._check(_canopy_doc(), source | {"source_canopy_grid_id": "other"})

    @pytest.mark.parametrize(
        "source",
        [
            None,
            {"name": "upload"},
            {"operation": "voxelize", "source_inventory_id": "inventory"},
        ],
        ids=["no_source", "upload", "voxelize"],
    )
    def test_other_moisture_grids_are_not_checked(self, source):
        self._check(_canopy_doc() | {"checksum": "xyz"}, source)

    def test_surface_only_request_passes(self):
        _check_lfmc_canopy(_surface_only_request(), {"surface": _surface_doc()})


class TestMakeSource:
    def test_round_trip(self):
        req = _minimal_request()
        source = _make_source(req, "test-domain", dict(_FIRE_GRID))
        assert source.name == "quicfire"
        assert source.domain_id == "test-domain"
        assert source.alignment.target == "domain"
        assert source.georeference.shape == (_NZ, _NY, _NX)
        assert source.canopy_bulk_density.grid_id == "canopy"
        assert source.topography is None

    def test_georeference_is_the_resolved_fire_grid(self):
        """The working fire-grid dict collapses to a plain Georeference3D —
        `nx`/`ny`/`nz`/`dx`/`dy`/`dz` are all derivable from shape, transform,
        and z_resolution."""
        source = _make_source(_minimal_request(), "test-domain", dict(_FIRE_GRID))
        geo = source.georeference
        assert geo.crs == _CRS
        assert geo.shape == (_NZ, _NY, _NX)
        assert tuple(geo.transform) == tuple(_FIRE_TRANSFORM)
        assert geo.transform[0] == _DX  # dx
        assert -geo.transform[4] == _DX  # dy
        assert geo.z_resolution == _DZ  # dz
        assert geo.z_origin == 0.0

    def test_with_optional_roles(self):
        req = QuicfireExportRequest(
            canopy_bulk_density=FieldSource(
                grid_id="c", band="bulk_density.foliage.live"
            ),
            canopy_moisture=FieldSource(grid_id="c", band="fuel_moisture.live"),
            canopy_savr=FieldSource(grid_id="c", band="savr.foliage"),
            surface_fuel_load=FieldSource(grid_id="s", band="fuel_load.1hr"),
            surface_fuel_depth=FieldSource(grid_id="s", band="fuel_depth"),
            surface_moisture=FieldSource(grid_id="m", band="fuel_moisture.1hr"),
            surface_savr=FieldSource(grid_id="s", band="savr.1hr"),
            topography=FieldSource(grid_id="t", band="elevation"),
        )
        source = _make_source(req, "test-domain", dict(_FIRE_GRID))
        assert source.topography.grid_id == "t"
        assert source.canopy_savr.band == "savr.foliage"
        assert source.surface_savr.band == "savr.1hr"


def _surface_only_request(
    alignment_override: dict | None = None,
) -> QuicfireExportRequest:
    kwargs = {
        "surface_fuel_load": FieldSource(grid_id="surface", band="fuel_load.1hr"),
        "surface_fuel_depth": FieldSource(grid_id="surface", band="fuel_depth"),
        "surface_moisture": FieldSource(grid_id="surface", band="fuel_moisture.1hr"),
    }
    if alignment_override is not None:
        kwargs["alignment"] = alignment_override
    return QuicfireExportRequest(**kwargs)


def _fire_grid_domain() -> dict:
    """A Domain whose bbox is exactly the canonical fire-grid footprint."""
    return {
        "id": "test-domain",
        "bbox": [
            _ORIGIN_X,
            _ORIGIN_Y - _NY * _DX,
            _ORIGIN_X + _NX * _DX,
            _ORIGIN_Y,
        ],
        "crs": {"type": "name", "properties": {"name": _CRS}},
    }


class TestSurfaceOnly:
    def test_iter_roles_lists_only_surface_roles(self):
        names = [n for n, _ in _iter_roles(_surface_only_request())]
        assert names == ["surface_fuel_load", "surface_fuel_depth", "surface_moisture"]

    def test_fire_grid_is_one_layer_with_alignment_dz(self):
        req = _surface_only_request(
            alignment_override={"target": "domain", "dx": _DX, "dy": _DX, "dz": 0.5}
        )
        fg = _build_fire_grid(req, _fire_grid_domain(), None, None)
        assert fg["nz"] == 1
        assert fg["z_origin"] == 0.0
        assert fg["dz"] == 0.5
        assert (fg["nx"], fg["ny"]) == (_NX, _NY)

    def test_grid_target_fire_grid_defaults_dz_to_one(self):
        ref_doc = _grid_doc(shape=(_NY, _NX))
        req = _surface_only_request(
            alignment_override={"target": "grid", "grid_id": "master"}
        )
        fg = _build_fire_grid(req, _fire_grid_domain(), None, ref_doc)
        assert fg["nz"] == 1
        assert fg["z_origin"] == 0.0
        assert fg["dz"] == 1.0

    def test_make_source_stores_null_canopy_roles(self):
        fire_grid = dict(_FIRE_GRID) | {"nz": 1}
        source = _make_source(_surface_only_request(), "test-domain", fire_grid)
        assert source.canopy_bulk_density is None
        assert source.canopy_moisture is None
        assert source.georeference.shape == (1, _NY, _NX)

    @pytest.mark.asyncio
    async def test_validate_request_without_canopy(self, monkeypatch):
        surface = _surface_doc(
            bands=_surface_doc()["bands"]
            + [
                {
                    "key": "fuel_moisture.1hr",
                    "type": "continuous",
                    "unit": "%",
                    "index": 3,
                }
            ]
        )

        async def fake_load_all_grids(_request, _owner_id, _domain_id):
            return {"surface": surface}

        monkeypatch.setattr(validators, "_load_all_grids", fake_load_all_grids)
        source = await validate_quicfire_request(
            _surface_only_request(), "owner", _fire_grid_domain()
        )
        assert source.canopy_bulk_density is None
        assert source.georeference.shape == (1, _NY, _NX)
        assert source.georeference.z_resolution == _DZ
        assert source.georeference.z_origin == 0.0


class TestGridTargetDz:
    def test_given_dz_used_without_canopy(self):
        req = _surface_only_request(
            alignment_override={"target": "grid", "grid_id": "master", "dz": 0.5}
        )
        fg = _build_fire_grid(
            req, _fire_grid_domain(), None, _grid_doc(shape=(_NY, _NX))
        )
        assert fg["dz"] == 0.5

    def test_given_dz_used_with_canopy(self):
        req = _minimal_request(
            alignment_override={"target": "grid", "grid_id": "master", "dz": 0.5}
        )
        canopy = _canopy_doc(z_resolution=0.5)
        fg = _build_fire_grid(
            req,
            _fire_grid_domain(),
            canopy["georeference"],
            _grid_doc(shape=(_NY, _NX)),
        )
        assert fg["dz"] == 0.5
        # Matches the canopy, so no error.
        _check_3d_role_vertical(
            canopy,
            FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
            "canopy_bulk_density",
            fg,
        )

    def test_given_dz_not_matching_canopy_rejected(self):
        req = _minimal_request(
            alignment_override={"target": "grid", "grid_id": "master", "dz": 0.5}
        )
        canopy = _canopy_doc(z_resolution=1.0)
        fg = _build_fire_grid(
            req,
            _fire_grid_domain(),
            canopy["georeference"],
            _grid_doc(shape=(_NY, _NX)),
        )
        with pytest.raises(HTTPException) as exc:
            _check_3d_role_vertical(
                canopy,
                FieldSource(grid_id="canopy", band="bulk_density.foliage.live"),
                "canopy_bulk_density",
                fg,
            )
        assert exc.value.status_code == 422


class TestRoleContractTable:
    """Static contract — make sure no role drifts silently."""

    def test_all_roles_covered(self):
        expected = {
            "canopy_bulk_density",
            "canopy_moisture",
            "canopy_savr",
            "surface_fuel_load",
            "surface_fuel_depth",
            "surface_moisture",
            "surface_savr",
            "topography",
        }
        assert set(_ROLE_CONTRACT) == expected

    def test_3d_roles_marked_as_3d(self):
        assert _ROLE_CONTRACT["canopy_bulk_density"][0] == 3
        assert _ROLE_CONTRACT["canopy_moisture"][0] == 3
        assert _ROLE_CONTRACT["canopy_savr"][0] == 3

    def test_2d_roles_marked_as_2d(self):
        for role in (
            "surface_fuel_load",
            "surface_fuel_depth",
            "surface_moisture",
            "surface_savr",
            "topography",
        ):
            assert _ROLE_CONTRACT[role][0] == 2
