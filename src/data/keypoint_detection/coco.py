"""Canonical COCO person selection for GT-box pose evaluation."""


def selected_instances(annotation, image_ids):
    selected = set(image_ids)
    return sorted(
        (a for a in annotation["annotations"]
         if a["image_id"] in selected and a["category_id"] == 1
         and not a.get("iscrowd", 0) and a["num_keypoints"] > 0),
        key=lambda a: (a["image_id"], a["id"]),
    )
