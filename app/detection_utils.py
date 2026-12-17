
def extract_detections(result):
    """Extract detected classes and confidence scores."""

    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        class_name = result.names[class_id]

        detections.append({
            "Class": class_name,
            "Confidence": round(confidence * 100, 2)
        })

    return detections


def get_detection_summary(detections):
    """Generate summary information."""

    if not detections:
        return {
            "total": 0,
            "classes": [],
            "highest_confidence": 0
        }

    return {
        "total": len(detections),
        "classes": sorted({
            item["Class"] for item in detections
        }),
        "highest_confidence": max(
            item["Confidence"] for item in detections
        )
    }
