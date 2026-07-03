from typing import Dict, Any


def validate_entities(data: Dict[str, Any]) -> bool:
    """
    Validate extracted entities. Returns True if at least minimal useful data exists.

    Args:
        data: The extracted entities dict.

    Returns:
        True if at least some usable entities exist, False if completely empty.
    """
    if not data or not isinstance(data, dict):
        return False

    patient_name = data.get("patient_name", "") or ""
    diseases = data.get("diseases", []) or []
    medications = data.get("medications", []) or []
    lab_tests = data.get("lab_tests", []) or []

    has_usable_data = bool(
        (patient_name and patient_name.strip() and patient_name != "Unknown")
        or (isinstance(diseases, list) and len(diseases) > 0 and any(str(d).strip() for d in diseases))
        or (isinstance(medications, list) and len(medications) > 0 and any(str(m).strip() for m in medications))
        or (isinstance(lab_tests, list) and len(lab_tests) > 0)
    )

    return has_usable_data