"""Convert the registered original benchmarks into inputs and separate targets."""
import argparse
import io
import json
import shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from src.config import load_json
from src.registry import load_model_record
from src.evaluation.mask_generation.metrics import shared_evaluator
from src.lineages.mask_generation.prompted_image_segmentation.components.postprocessors import encode_mask

def point_groups(data, name, maximum):
    """Original LVIS interior points or original SA-1B provided point prompts."""
    count = 0
    if name == "SA-1B-val":
        for file in sorted(data.rglob("sa_*.json")):
            image = file.with_suffix(".jpg")
            if not image.is_file():
                continue
            rows = []
            for index, annotation in enumerate(
                json.loads(file.read_text()).get("annotations", [])
            ):
                if not annotation.get("point_coords"):
                    continue
                rows.append(
                    {
                        "sample_id": f"{file.stem}:{index}",
                        "image": str(image.relative_to(data)),
                        "point": annotation["point_coords"][0],
                        "original": {
                            "annotation_file": str(file.relative_to(data)),
                            "annotation_index": index,
                        },
                    }
                )
                count += 1
                if maximum and count >= maximum:
                    break
            if rows:
                yield rows
            if maximum and count >= maximum:
                return
    else:
        from urllib.parse import urlparse

        import cv2
        import numpy as np
        from pycocotools.coco import COCO

        coco = COCO(str(data / "annotations/lvis_v1_val.json"))
        for image_id in sorted(coco.getImgIds()):
            info = coco.imgs[image_id]
            if info.get("coco_url"):
                url = Path(urlparse(info["coco_url"]).path)
                image = Path(url.parent.name) / url.name
            else:
                image = Path("val2017") / info.get("file_name", f"{image_id:012d}.jpg")
            if not (data / image).is_file():
                raise FileNotFoundError(data / image)
            rows = []
            for annotation in coco.imgToAnns[image_id]:
                if annotation.get("iscrowd", False):
                    continue
                truth = coco.annToMask(annotation).astype(np.uint8)
                if not truth.any():
                    continue
                (y, x) = np.unravel_index(
                    cv2.distanceTransform(truth, cv2.DIST_L2, 5).argmax(), truth.shape
                )
                rows.append(
                    {
                        "sample_id": str(annotation["id"]),
                        "image": str(image),
                        "point": [int(x), int(y)],
                        "original": {"annotation_id": annotation["id"]},
                    }
                )
                count += 1
                if maximum and count >= maximum:
                    break
            if rows:
                yield rows
            if maximum and count >= maximum:
                return


def point_samples(data, name, maximum, output):
    metric = shared_evaluator()
    if name != "SA-1B-val":
        from pycocotools.coco import COCO
        coco = COCO(str(data / "annotations/lvis_v1_val.json"))
    for group in point_groups(data, name, maximum):
        for item in group:
            original = item["original"]
            if name == "SA-1B-val":
                annotation = json.loads((data/original["annotation_file"]).read_text())["annotations"][original["annotation_index"]]
                truth = metric.canonical_rle(annotation["segmentation"])
            else:
                truth = coco.annToRLE(coco.anns[original["annotation_id"]])
            yield {"sample_id":item["sample_id"],"kind":"image-point","image":str(data/item["image"]),"point":item["point"]}, {"sample_id":item["sample_id"],"target":encode_mask(truth)}

def parquet_samples(data, name, maximum, output):
    import pyarrow.parquet as pq
    images = output/"images"; images.mkdir(exist_ok=True)
    pattern = "test-*.parquet" if name == "finegrain-product-masks-lite" else "level_0-*.parquet"
    count = 0
    for path in sorted((data/"data").glob(pattern)):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                key = str(count)
                with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                    image = image.convert("RGB"); image.save(images/(key+".png"))
                    width,height = image.size
                request={"sample_id":key,"image":str(images/(key+".png"))}
                if name == "finegrain-product-masks-lite":
                    with Image.open(io.BytesIO(row["mask"]["bytes"])) as image:truth=np.asarray(image.convert("L"))>=128
                    y,x=np.where(truth)
                    box=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1] if len(x) else [0,0,width,height]
                    request.update(kind="image-box",box=box)
                    target=encode_mask(truth)
                else:
                    request.update(kind="image-text",text=row["expression"])
                    masks=row["masks"]
                    if isinstance(masks,str):masks=json.loads(masks)
                    target=[encode_mask(shared_evaluator().canonical_rle(json.loads(m) if isinstance(m,str) else m)) for m in masks]
                yield request,{"sample_id":key,"target":target}
                count+=1
                if maximum and count>=maximum:return

def medical_samples(data, spec, maximum, frames, output):
    import SimpleITK as sitk
    root=data/"FLARE22Train"
    for case in spec["cases"][:maximum or None]:
        name=Path(case).name.removesuffix(".nii.gz")
        truth=sitk.GetArrayFromImage(sitk.ReadImage(str(root/"labels"/(name+".nii.gz"))))
        indices=list(range(len(truth)))
        if frames:indices=[i for i in indices if (truth[i]>0).any()][:frames]
        truth=truth[indices]
        labels=[int(x) for x in np.unique(truth) if x>0]
        boxes=[]
        for z,image in enumerate(truth):
            for label in labels:
                y,x=np.where(image==label)
                if len(x):boxes.append({"slice":z,"label":label,"box":[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]})
        request={"sample_id":name,"kind":"volume-box","volume_file":str(root/"images"/(name+"_0000.nii.gz")),"slice_indices":indices,"boxes":boxes,"object_ids":labels}
        targets=[{"sample_id":f"{name}:{label}","target":encode_mask(truth==label)} for label in labels]
        yield request,targets

def video_samples(data, name, maximum, frames, output):
    sec=name=="SeCVOS"
    root=data if sec else data/"DAVIS"
    source_frames=root/("JPEGImages" if sec else "JPEGImages/480p")
    annotations=root/("Annotations" if sec else "Annotations/480p")
    videos=(root/("video_id.txt" if sec else "ImageSets/2017/val.txt")).read_text().split()[:maximum or None]
    for video in videos:
        names=sorted(p.stem for p in (source_frames/video).glob("*.jpg"))[:frames or None]
        if len(names)<3:raise ValueError("Video evaluation needs at least three frames")
        frame_dir=output/"frames"/video
        if frame_dir.exists():shutil.rmtree(frame_dir)
        frame_dir.mkdir(parents=True,exist_ok=True)
        for frame in names:
            link=frame_dir/(frame+".jpg")
            if not link.exists():link.symlink_to(source_frames/video/(frame+".jpg"))
        initial=output/"initial_masks"/video
        if initial.exists():shutil.rmtree(initial)
        initial.mkdir(parents=True,exist_ok=True)
        score_by_object={}
        if sec:
            object_paths={p.name:p for p in (annotations/video).iterdir() if p.is_dir()}
            for obj,directory in sorted(object_paths.items()):
                available=sorted(p for p in directory.glob("*.png") if p.stem in names)
                if len(available)<3:continue
                destination=initial/obj;destination.mkdir(exist_ok=True)
                shutil.copy2(available[0],destination/available[0].name)
                score_by_object[obj]=[p.stem for p in available[1:-1]]
            ids=list(score_by_object)
        else:
            with Image.open(annotations/video/(names[0]+".png")) as im:initial_labels=np.asarray(im)
            ids=[int(x) for x in np.unique(initial_labels) if x not in (0,255)]
            shutil.copy2(annotations/video/(names[0]+".png"),initial/(names[0]+".png"))
            score_by_object={str(obj):names[1:-1] for obj in ids}
        targets=[]
        for obj in ids:
            for frame in score_by_object[str(obj)]:
                if sec:
                    with Image.open(object_paths[obj]/(frame+".png")) as im:truth=np.asarray(im)>0
                else:
                    with Image.open(annotations/video/(frame+".png")) as im:labels=np.asarray(im)
                    truth=labels==obj
                row={"sample_id":f"{video}/{obj}/{frame}.png","group":f"{video}/{obj}","target":encode_mask(truth)}
                if not sec:row["valid"]=encode_mask(labels!=255)
                targets.append(row)
        yield {"sample_id":video,"kind":"video-mask","video":video,"frames_dir":str(output/"frames"),"initial_masks_dir":str(output/"initial_masks"),"score_frames":names[1:-1],"score_frames_by_object":score_by_object,"object_ids":ids},targets

def gold_samples(data, maximum, output):
    metric=shared_evaluator();count=0
    for subset,prefix in metric.GOLD_SUBSETS.items():
        for annotator in ("a","b","c"):
            gt=json.loads((data/"gt-annotations"/f"gold_{prefix}_merged_{annotator}_release_test.json").read_text())
            annotations=defaultdict(list)
            for ann in gt["annotations"]:
                if not ann.get("iscrowd",False):annotations[ann["image_id"]].append(ann["segmentation"])
            for info in gt["images"]:
                key=f"{subset}/{annotator}/{info['id']}"
                yield {"sample_id":key,"kind":"image-text","image":str(metric.gold_image_path(data,info["file_name"])),"text":info["text_input"],"group":subset},{"sample_id":key,"group":subset,"target":[encode_mask(metric.rle_on_image_grid(m,info["height"],info["width"])) for m in annotations[info["id"]]]}
                count+=1
                if maximum and count>=maximum:return

def prepare(record, output, maximum=0, frames=0):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    (output/"preparation.json").unlink(missing_ok=True)
    data=Path(record["dataset_path"]);name=record["benchmark"];spec=record["options"]
    if name in ("SA-1B-val","COCO-2017"):source=point_samples(data,name,maximum,output)
    elif name in ("PBench","finegrain-product-masks-lite"):source=parquet_samples(data,name,maximum,output)
    elif name=="FLARE22Train":source=medical_samples(data,spec,maximum,frames,output)
    elif name in ("DAVIS-2017","SeCVOS"):source=video_samples(data,name,maximum,frames,output)
    elif name=="SACo-Gold":source=gold_samples(data,maximum,output)
    else:raise KeyError(name)
    requests=units=0
    with (output/"requests.jsonl").open("w") as inputs,(output/"ground_truth.jsonl").open("w") as targets:
        for request,target in source:
            inputs.write(json.dumps(request,ensure_ascii=False)+"\n");requests+=1
            for row in target if isinstance(target,list) else [target]:
                targets.write(json.dumps(row,ensure_ascii=False)+"\n");units+=1
    if not requests or not units:raise ValueError("Prepared benchmark is empty")
    if not maximum and not frames and spec.get("count"):
        actual = units if name == "FLARE22Train" else requests
        if actual != spec["count"]:
            raise ValueError(f"Prepared benchmark has {actual}/{spec['count']} expected units")
    meta={"model_id":record["model_id"],"benchmark":name,"requests":requests,"evaluation_records":units,"max_samples":maximum,"max_frames":frames,"scope":"limited" if maximum or frames else "full"}
    (output/"preparation.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    return meta

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-samples",type=int,default=0)
    parser.add_argument("--max-frames",type=int,default=0)
    args=parser.parse_args()
    if args.max_samples<0 or args.max_frames<0:parser.error("Limits must be nonnegative")
    project=Path(__file__).resolve().parents[4]
    print(json.dumps(prepare(load_model_record(args.model_id,project),args.output,args.max_samples,args.max_frames),ensure_ascii=False))

if __name__=="__main__":main()
