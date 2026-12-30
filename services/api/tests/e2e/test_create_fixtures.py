"""
End-to-end tests that run each pipeline through the deployed API.

Each test creates a grid, inventory, feature, point cloud or export through the
full API → Cloud Tasks → backend service pipeline and checks that it completes.
Chained tests (PIM treemap → PIM inventory → tree voxels; FBFM40 → lookup)
build on the resources earlier tests created in the same session, and
@pytest.mark.dependency skips them when their source failed.

By default nothing is published. To regenerate the static fixtures other
services' integration tests read, publish each output to its
``static-test-*`` path and write its JSON template, then commit the templates:
    cd services/api && E2E_PUBLISH_FIXTURES=1 uv run pytest tests/e2e/ -v --log-cli-level=INFO

`blue_mountain_domain` is `pad_to_resolution=2`, so every 2 m
Domain-anchored fetch lands on origin `(720226, 5190646)` — the same
lattice the tree-inventory voxelizer snaps to.
"""

import io
import json
import zipfile

import httpx
import pytest


@pytest.mark.dependency()
def test_create_blue_mtn_pim_treemap(
    create_static_fixture, client, blue_mountain_domain
):
    """Create static TreeMap PIM fixture on Blue Mountain domain."""
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/pim/treemap",
        body={},
        static_name="static-test-blue-mtn-pim-treemap",
    )


@pytest.mark.dependency(depends=["test_create_blue_mtn_pim_treemap"])
def test_create_blue_mtn_pim_inventory(
    create_static_inventory_fixture, client, blue_mountain_domain
):
    """Create static PIM inventory fixture on Blue Mountain domain."""
    create_static_inventory_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/inventories/tree/pim",
        body={
            "source_pim_grid_id": "static-test-blue-mtn-pim-treemap",
            "seed": 898870608,
        },
        static_name="static-test-blue-mtn-pim-inventory",
        dependencies={"grids": ["static-test-blue-mtn-pim-treemap"]},
    )


@pytest.mark.dependency(depends=["test_create_blue_mtn_pim_inventory"])
def test_create_blue_mtn_tree_inventory_voxels(
    create_static_fixture, client, blue_mountain_domain
):
    """Create static 3D tree voxel grid fixture from Blue Mountain PIM inventory.

    Bands cover both general 3D-grid testing (volume_fraction,
    bulk_density.foliage.live) and the canopy roles QUIC-Fire export needs
    (fuel_moisture.live, savr.foliage).
    """
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/voxelize/inventory/tree",
        body={
            "source_inventory_id": "static-test-blue-mtn-pim-inventory",
            "resolution": {"horizontal": 2, "vertical": 1},
            "bands": [
                "volume_fraction",
                "bulk_density.foliage.live",
                "fuel_moisture.live",
                "savr.foliage",
            ],
            "biomass_source": {
                "type": "allometry",
                "equations": "nsvb",
                "components": ["foliage"],
                "component_states": {"foliage": {"live": 1.0, "dead": 0.0}},
            },
            "seed": 42,
        },
        static_name="static-test-blue-mtn-tree-inventory-voxels",
        dependencies={"inventories": ["static-test-blue-mtn-pim-inventory"]},
    )


@pytest.mark.dependency()
def test_create_blue_mtn_naip_chm(create_static_fixture, client, blue_mountain_domain):
    """Create static NAIP CHM fixture on Blue Mountain domain."""
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/canopy/naip",
        body={},
        static_name="static-test-blue-mtn-naip-chm",
    )


@pytest.mark.dependency(depends=["test_create_blue_mtn_naip_chm"])
def test_create_blue_mtn_chm_inventory(
    create_static_inventory_fixture, client, blue_mountain_domain
):
    """Create static CHM inventory fixture on Blue Mountain domain."""
    create_static_inventory_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/inventories/tree/chm",
        body={"source_chm_grid_id": "static-test-blue-mtn-naip-chm"},
        static_name="static-test-blue-mtn-chm-inventory",
        dependencies={"grids": ["static-test-blue-mtn-naip-chm"]},
    )


@pytest.mark.dependency()
def test_create_blue_mtn_landfire_fbfm13(
    create_static_fixture, client, blue_mountain_domain
):
    """Create LANDFIRE FBFM13 fixture at 2 m, Domain-anchored.

    Exercises the inline `alignment.target="domain", resolution=2` path on
    the LANDFIRE FBFM13 handler -- no separate resample step.
    """
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/fbfm13/landfire",
        body={
            "alignment": {"target": "domain", "resolution": 2, "method": "nearest"},
        },
        static_name="static-test-blue-mtn-landfire-fbfm13",
    )


@pytest.mark.dependency(depends=["test_create_blue_mtn_landfire_fbfm13"])
def test_create_blue_mtn_lookup_fbfm13(
    create_static_fixture, client, blue_mountain_domain
):
    """Create FBFM13 lookup grid at 2 m with the three surface roles
    QUIC-Fire needs (fuel_load.1hr, fuel_depth, savr.1hr)."""
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/lookup/fbfm13",
        body={
            "source_grid_id": "static-test-blue-mtn-landfire-fbfm13",
            "bands": ["fuel_load.1hr", "fuel_depth", "savr.1hr"],
        },
        static_name="static-test-blue-mtn-lookup-fbfm13",
        dependencies={"grids": ["static-test-blue-mtn-landfire-fbfm13"]},
    )


@pytest.mark.dependency()
def test_create_blue_mtn_landfire_fbfm40(
    create_static_fixture, client, blue_mountain_domain
):
    """Create LANDFIRE FBFM40 fixture at 2 m, Domain-anchored.

    Exercises the inline `alignment.target="domain", resolution=2` path on
    the LANDFIRE FBFM40 handler — no separate resample step.
    """
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/fbfm40/landfire",
        body={
            "alignment": {"target": "domain", "resolution": 2, "method": "nearest"},
        },
        static_name="static-test-blue-mtn-landfire-fbfm40",
    )


@pytest.mark.dependency(depends=["test_create_blue_mtn_landfire_fbfm40"])
def test_create_blue_mtn_lookup_fbfm40(
    create_static_fixture, client, blue_mountain_domain
):
    """Create FBFM40 lookup grid at 2 m with the three surface roles
    QUIC-Fire needs (fuel_load.fine_dead, fuel_depth, savr.fine_dead)."""
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/lookup/fbfm40",
        body={
            "source_grid_id": "static-test-blue-mtn-landfire-fbfm40",
            "bands": ["fuel_load.fine_dead", "fuel_depth", "savr.fine_dead"],
        },
        static_name="static-test-blue-mtn-lookup-fbfm40",
        dependencies={"grids": ["static-test-blue-mtn-landfire-fbfm40"]},
    )


@pytest.mark.dependency()
def test_create_blue_mtn_landfire_fccs(
    create_static_fixture, client, blue_mountain_domain
):
    """Create LANDFIRE FCCS fixture at 2 m, Domain-anchored.

    Exercises the inline `alignment.target="domain", resolution=2` path on
    the LANDFIRE FCCS handler — no separate resample step.
    """
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/fccs/landfire",
        body={
            "alignment": {"target": "domain", "resolution": 2, "method": "nearest"},
        },
        static_name="static-test-blue-mtn-landfire-fccs",
    )


@pytest.mark.dependency(depends=["test_create_blue_mtn_landfire_fccs"])
def test_create_blue_mtn_lookup_fccs(
    create_static_fixture, client, blue_mountain_domain
):
    """Create FCCS lookup grid at 2 m with a representative band subset
    (dead 1hr fuel load, duff depth, live herbaceous fuel load).

    FCCS has no fuel_depth/savr equivalent to the FBFM13/FBFM40 QUIC-Fire
    role set -- FOFEM only provides fuel loads plus duff_depth -- so this
    fixture exercises a representative cross-section instead.
    """
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/lookup/fccs",
        body={
            "source_grid_id": "static-test-blue-mtn-landfire-fccs",
            "bands": ["fuel_load.1hr", "duff_depth", "fuel_load.live_herb"],
        },
        static_name="static-test-blue-mtn-lookup-fccs",
        dependencies={"grids": ["static-test-blue-mtn-landfire-fccs"]},
    )


@pytest.mark.dependency()
def test_create_blue_mtn_landfire_topography(
    create_static_fixture, client, blue_mountain_domain
):
    """Create LANDFIRE topography fixture at 2 m with all three bands
    (elevation, slope, aspect). QUIC-Fire only consumes `elevation`, but
    the multi-band shape is also exercised by exporter integration tests."""
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/topography/landfire",
        body={
            "alignment": {"target": "domain", "resolution": 2},
            "bands": ["elevation", "slope", "aspect"],
        },
        static_name="static-test-blue-mtn-landfire-topography",
    )


@pytest.mark.dependency()
def test_create_blue_mtn_uniform_moisture(
    create_static_fixture, client, blue_mountain_domain
):
    """Create uniform surface-moisture fixture at 2 m with
    `fuel_moisture.1hr = 6.0 %`."""
    create_static_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/uniform",
        body={
            "resolution": 2,
            "bands": [{"key": "fuel_moisture.1hr", "value": 6.0}],
        },
        static_name="static-test-blue-mtn-uniform-moisture",
    )


@pytest.mark.dependency(
    depends=[
        "test_create_blue_mtn_tree_inventory_voxels",
        "test_create_blue_mtn_lookup_fbfm40",
        "test_create_blue_mtn_landfire_topography",
        "test_create_blue_mtn_uniform_moisture",
    ]
)
def test_create_blue_mtn_quicfire_export(create_export, blue_mountain_domain):
    """Export the Blue Mountain grids to QUIC-Fire and open the zip file.

    The exporter integration tests compare the values in the ``.dat`` files
    with the source grids. This test checks that the exporter can run the
    export document that the API writes.
    """
    canopy = "static-test-blue-mtn-tree-inventory-voxels"
    surface = "static-test-blue-mtn-lookup-fbfm40"
    topography = "static-test-blue-mtn-landfire-topography"
    moisture = "static-test-blue-mtn-uniform-moisture"
    export = create_export(
        domain_id=blue_mountain_domain["id"],
        endpoint="/grids/exports/quicfire",
        body={
            "canopy_bulk_density": {
                "grid_id": canopy,
                "band": "bulk_density.foliage.live",
            },
            "canopy_moisture": {"grid_id": canopy, "band": "fuel_moisture.live"},
            "canopy_savr": {"grid_id": canopy, "band": "savr.foliage"},
            "surface_fuel_load": {"grid_id": surface, "band": "fuel_load.fine_dead"},
            "surface_fuel_depth": {"grid_id": surface, "band": "fuel_depth"},
            "surface_savr": {"grid_id": surface, "band": "savr.fine_dead"},
            "surface_moisture": {"grid_id": moisture, "band": "fuel_moisture.1hr"},
            "topography": {"grid_id": topography, "band": "elevation"},
        },
        dependencies={"grids": [canopy, surface, topography, moisture]},
    )

    # Not the API client: its API-KEY header must not go to the storage host.
    download = httpx.get(export["signed_url"], timeout=60.0)
    assert download.status_code == 200, download.text
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        assert {
            "treesrhof.dat",
            "treesmoist.dat",
            "treesfueldepth.dat",
            "treesss.dat",
            "topo.dat",
            "metadata.json",
            "domain.geojson",
        } <= set(archive.namelist())
        fire_grid = json.loads(archive.read("metadata.json"))["fire_grid"]
    assert (fire_grid["nx"], fire_grid["ny"]) == (654, 442)
    assert (fire_grid["dx"], fire_grid["dy"]) == (2.0, 2.0)


@pytest.mark.dependency()
def test_create_blue_mtn_osm_roads(
    create_static_feature_fixture, client, blue_mountain_domain
):
    """Create OSM road feature fixture on Blue Mountain domain.

    Exercises the etcher worker's road extraction pipeline and produces a
    static GeoParquet blob for the feature data streaming endpoint tests.
    """
    create_static_feature_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/features/road/osm",
        body={"name": "static-test-blue-mtn-osm-roads"},
        static_name="static-test-blue-mtn-osm-roads",
    )


@pytest.mark.dependency()
def test_create_blue_mtn_osm_water(
    create_static_feature_fixture, client, blue_mountain_domain
):
    """Create OSM water feature fixture on Blue Mountain domain.

    Exercises the etcher worker's water extraction pipeline and produces a
    static GeoParquet blob for the feature data streaming endpoint tests.
    """
    create_static_feature_fixture(
        client=client,
        domain_id=blue_mountain_domain["id"],
        endpoint="/features/water/osm",
        body={"name": "static-test-blue-mtn-osm-water"},
        static_name="static-test-blue-mtn-osm-water",
    )


@pytest.mark.dependency()
def test_create_blackfoot_3dep_point_cloud(
    create_static_point_cloud_fixture, client, blackfoot_domain
):
    """Create a static 3DEP point cloud fixture on the Blackfoot domain.

    Blackfoot rather than Blue Mountain: Blue Mountain has no 3DEP lidar at all
    (it is this PR's zero-coverage negative test), while Blackfoot is fully
    covered by a single acquisition — one acquisition means no seam, so the
    fixture is deterministic. It is also already the domain behind
    ``static-test-blackfoot-chm``, which is what #330 will build from this
    cloud.

    This is the only fixture that exercises the API -> Cloud Tasks -> lakitu
    path, so it doubles as the end-to-end check that the worker is reachable
    and wired up.

    The acquisition is pinned rather than auto-selected. The catalog is live and
    USGS publishes new surveys, so an unpinned fetch could silently regenerate
    this fixture from different lidar on a later run.
    """
    completed = create_static_point_cloud_fixture(
        client=client,
        domain_id=blackfoot_domain["id"],
        endpoint="/pointclouds/3dep",
        body={
            "name": "static-test-blackfoot-3dep",
            "datasets": ["MT_Statewide_P3_4_B21"],
        },
        static_name="static-test-blackfoot-3dep",
    )

    # Guard the properties #330 depends on, so a regenerated fixture that is
    # subtly wrong fails here rather than in a downstream CHM test.
    assert completed["type"] == "als"
    assert completed["source"]["datasets"] == ["MT_Statewide_P3_4_B21"]
    assert completed["source"]["coverage_fraction"] == 1.0
    assert completed["georeference"]["crs"] == "EPSG:32612"
    # Ground and unclassified: a CHM needs both a surface and returns above it.
    assert {1, 2} <= set(completed["summary"]["point_classes"])
    assert completed["summary"]["point_count"] > 1_000_000


@pytest.mark.dependency(depends=["test_create_blackfoot_3dep_point_cloud"])
def test_create_blackfoot_point_cloud_chm(
    create_static_fixture, client, blackfoot_domain
):
    """Build a CHM grid from the static 3DEP cloud (#330).

    The first half of #330's acceptance criterion: point cloud -> CHM grid. The
    cloud carries ASPRS ground classification, so ground is read rather than
    inferred, and `source.ground` records that.
    """
    completed = create_static_fixture(
        client=client,
        domain_id=blackfoot_domain["id"],
        endpoint="/grids/canopy/point_cloud",
        body={"source_point_cloud_id": "static-test-blackfoot-3dep"},
        static_name="static-test-blackfoot-point-cloud-chm",
        dependencies={"pointclouds": ["static-test-blackfoot-3dep"]},
    )

    # The band the downstream tree detection validates on.
    band = completed["bands"][0]
    assert band["key"] == "chm"
    assert band["unit"] == "m"
    # Ground came from the classification, and was well constrained.
    ground = completed["source"]["ground"]
    assert ground["ground_source"] == "classification"
    assert ground["ground_coverage"] > 0.5
    # Conifer forest, not terrain: a ground-normalization failure would put the
    # maximum in the hundreds, since this cloud spans 1026-1274 m elevation.
    assert 20.0 < band["summary"]["max"] < 60.0


@pytest.mark.dependency(depends=["test_create_blackfoot_point_cloud_chm"])
def test_create_blackfoot_point_cloud_chm_inventory(
    create_static_inventory_fixture, client, blackfoot_domain
):
    """Detect trees in the point-cloud CHM (#330).

    The second half of the acceptance criterion: the grid built from a point
    cloud is interchangeable with the Meta/NAIP/LANDFIRE CHM sources, so the
    existing individual-tree-detection endpoint consumes it unchanged.
    """
    completed = create_static_inventory_fixture(
        client=client,
        domain_id=blackfoot_domain["id"],
        endpoint="/inventories/tree/chm",
        body={"source_chm_grid_id": "static-test-blackfoot-point-cloud-chm"},
        static_name="static-test-blackfoot-point-cloud-chm-inventory",
        dependencies={"grids": ["static-test-blackfoot-point-cloud-chm"]},
    )

    assert {"x", "y", "height"} <= {c["key"] for c in completed["columns"]}
