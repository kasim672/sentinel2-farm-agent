from agent.verifier import verify_numbers

OUT = [{"mean": 0.4523, "irrigated_area_ha": 23.96, "valid_pixel_count": 5990,
        "provenance": {"actual_date": "2023-05-17", "valid_pixel_fraction": 0.93,
                       "stac_item_ids": ["S2A_MSIL2A_20230517T080611_R078_T37RDP"]}}]


def test_supported_rounding_and_units():
    a = "Mean NDVI 0.45 on 2023-05-17, area 23.96 ha (239,600 m2), valid 93%."
    assert verify_numbers(a, OUT)["ok"]


def test_unsupported_number_flagged():
    r = verify_numbers("Mean NDVI is 0.71 and area 23.96 ha.", OUT)
    assert not r["ok"] and r["unsupported"] == ["0.71"]


def test_dates_and_ids_ignored():
    assert verify_numbers("Scene S2A_MSIL2A_20230517T080611_R078_T37RDP on 2023-05-17.", OUT)["ok"]
