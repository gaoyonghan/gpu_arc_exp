def decode_query_boxes(processor, outputs, original_sizes, threshold):
    results = processor.post_process_object_detection(outputs, target_sizes=original_sizes, threshold=threshold)
    detections = []
    for result in results:
        boxes = result["boxes"].tolist()
        scores = result["scores"].tolist()
        labels = result["labels"].tolist()
        detections.append([
            {"class_id": labels[i], "score": scores[i], "bbox_xyxy": boxes[i]}
            for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        ])
    return detections
