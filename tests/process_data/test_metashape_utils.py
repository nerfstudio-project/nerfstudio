"""
Metashape data processing tests
"""

import json
from pathlib import Path
from typing import Dict

import pytest

from nerfstudio.process_data.metashape_utils import metashape_to_json


def _write_metashape_xml(xml_path: Path, calibrations_xml: str, sensor_type: str = "frame") -> None:
    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<document version="2.0.0">
  <chunk label="Chunk 1" enabled="true">
    <sensors next_id="1">
      <sensor id="0" label="TestCamera" type="{sensor_type}">
        <resolution width="8192" height="5460"/>
        {calibrations_xml}
      </sensor>
    </sensors>
    <cameras next_id="1">
      <camera id="0" sensor_id="0" label="frame_00916.JPG" enabled="true">
        <transform>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</transform>
      </camera>
    </cameras>
  </chunk>
</document>
"""
    xml_path.write_text(xml_content, encoding="utf-8")


INITIAL_CALIBRATION = """
        <calibration type="frame" class="initial">
          <resolution width="8192" height="5460"/>
          <f>8198.1398837749639</f>
          <cx>13.848918067831651</cx>
          <cy>7.4206100638854391</cy>
          <k1>-0.046558024925952915</k1>
          <k2>0.029286170983477539</k2>
          <k3>-0.10707991933012542</k3>
          <p1>-0.001106951900566124</p1>
          <p2>0.00081774046044070245</p2>
        </calibration>
"""

ADJUSTED_CALIBRATION = """
        <calibration type="frame" class="adjusted">
          <resolution width="8192" height="5460"/>
          <f>8196.7200103077303</f>
          <cx>15.476747529783244</cx>
          <cy>16.094633444401069</cy>
          <k1>-0.044669927911113239</k1>
          <k2>0.020777169125389666</k2>
          <k3>-0.091246280082096648</k3>
          <p1>-0.0012903498172257642</p1>
          <p2>0.00076745722759382934</p2>
        </calibration>
"""

UNCLASSED_CALIBRATION = """
        <calibration type="frame">
          <resolution width="8192" height="5460"/>
          <f>8190.0</f>
          <cx>1.5</cx>
          <cy>-2.5</cy>
          <k1>-0.01</k1>
          <k2>0.02</k2>
          <k3>-0.03</k3>
          <p1>0.001</p1>
          <p2>-0.002</p2>
        </calibration>
"""

EXPECTED_INITIAL = {
    "fl_x": 8198.1398837749639,
    "fl_y": 8198.1398837749639,
    "cx": 4096.0 + 13.848918067831651,
    "cy": 2730.0 + 7.4206100638854391,
    "k1": -0.046558024925952915,
    "k2": 0.029286170983477539,
    "k3": -0.10707991933012542,
    "k4": 0.0,
    "p1": -0.001106951900566124,
    "p2": 0.00081774046044070245,
}

EXPECTED_ADJUSTED = {
    "fl_x": 8196.7200103077303,
    "fl_y": 8196.7200103077303,
    "cx": 4096.0 + 15.476747529783244,
    "cy": 2730.0 + 16.094633444401069,
    "k1": -0.044669927911113239,
    "k2": 0.020777169125389666,
    "k3": -0.091246280082096648,
    "k4": 0.0,
    "p1": -0.0012903498172257642,
    "p2": 0.00076745722759382934,
}

EXPECTED_UNCLASSED = {
    "fl_x": 8190.0,
    "fl_y": 8190.0,
    "cx": 4096.0 + 1.5,
    "cy": 2730.0 - 2.5,
    "k1": -0.01,
    "k2": 0.02,
    "k3": -0.03,
    "k4": 0.0,
    "p1": 0.001,
    "p2": -0.002,
}


@pytest.mark.parametrize(
    ("calibrations_xml", "expected"),
    [
        (INITIAL_CALIBRATION + ADJUSTED_CALIBRATION, EXPECTED_ADJUSTED),
        (ADJUSTED_CALIBRATION + INITIAL_CALIBRATION, EXPECTED_ADJUSTED),
        (INITIAL_CALIBRATION, EXPECTED_INITIAL),
        (UNCLASSED_CALIBRATION, EXPECTED_UNCLASSED),
    ],
    ids=["initial_then_adjusted", "adjusted_then_initial", "initial_only", "unclassed_only"],
)
def test_metashape_calibration_selection(tmp_path: Path, calibrations_xml: str, expected: Dict[str, float]):
    """Test that metashape_to_json prefers adjusted calibration and falls back otherwise."""
    xml_path = tmp_path / "cameras.xml"
    _write_metashape_xml(xml_path, calibrations_xml)

    metashape_to_json({"frame_00916": Path("images/frame_00916.JPG")}, xml_path, tmp_path)

    data = json.loads((tmp_path / "transforms.json").read_text(encoding="utf-8"))
    frame = data["frames"][0]
    for key, value in expected.items():
        assert frame[key] == pytest.approx(value)
