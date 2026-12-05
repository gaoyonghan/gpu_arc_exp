# 分类模型的 GT 来源

模块名相对于 `src.evaluation.classification.benchmarks`。`DATA` 代表数据集根目录，`MODEL` 代表旧交付包中该模型的目录。每条命令末尾添加 `--output <GT 文件路径>`。Parquet 分卷按文件名顺序传入。表中样本数来自交付包的具体评测范围。

其中 64 个模型可从数据集生成 GT，14 个使用旧交付包的带标签索引，48 个使用该次评测保存的 `annotations.json`。后两组需要相应文件；带 `smoke` 的路径仅覆盖当次小样本。

| 模型 | 数据集 | 样本数 | 转换模块和参数 |
|---|---|---:|---|
| `Ahmed9275/Vit-Cifar100` | CIFAR-100 | 10000 | `parquet_images --shards "$DATA/datasets_171_200/cifar100/raw/cifar100/"test*.parquet --image-column img --labels fine_label` |
| `Anzhc/Race-Classification-FairFace-YOLOv8` | FairFace | 10954 | `parquet_images --shards "$DATA/FairFace/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet" --labels race --image-column image --class-map src/evaluation/classification/benchmarks/class_maps/parquet_Anzhc.json` |
| `Bombek1/ai-image-detector-siglip-dinov2` | AIGCDetectionBenchmark | 152598 | `image_folders --image-dir "$DATA/AIGCDetectionBenchmark/test" --class-map src/evaluation/classification/benchmarks/class_maps/aigc_bombek.json` |
| `CynthiaCR/emotions_classifier` | FastJobs/Visual_Emotional_Analysis | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/score_classification/annotations.json"` |
| `Diginsa/Plant-Disease-Detection-Project` | plantvillage | 10709 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m071/m71-Plant-Disease-Detection-Project/standardized_classification/annotations.json"` |
| `DrishtiSharma/finetuned-ViT-human-action-recognition-v1` | har_test | 5400 | `released_annotations --annotations "$MODEL/result/run_001/standardized_classification/annotations.json"` |
| `ENOT-AutoDL/imagenet-benchmark` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `HHousen/household-rooms` | MIT Indoor67 | 98 | `released_annotations --annotations "$MODEL/inference/native/indices/186.jsonl"` |
| `Hemant201/hmansukhaniModel` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `JuanMa360/room-classifier` | house-rooms | 5250 | `image_folders --image-dir "$DATA/house-rooms/House_Room_Dataset" --class-map src/evaluation/classification/benchmarks/class_maps/house_rooms.json` |
| `LH-Tech-AI/GyroScope` | ImageNet-1K val × 4 rotations | 200000 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m152/evaluation/annotations.json"` |
| `LishaV01/agriculture-crop-disease-detection` | FC45DHLpd | 9708 | `released_annotations --annotations "$MODEL/inference/native/indices/185.jsonl"` |
| `MBZUAI/swiftformer-xs` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `Marcblanes/iabdmarcblanes_model` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `Modotte/AIRealNet` | OpenFake | 10000 | `released_annotations --annotations "$MODEL/inference/native/indices/181.jsonl"` |
| `NYUAD-ComNets/NYUAD_AI-generated_images_detector` | Synthbuster + RAISE | 900 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m072/standardized_classification/annotations.json"` |
| `Pavarissy/ConvNextV2-large-DogBreed` | Udacity dogImages/test | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/score_classification/annotations.json"` |
| `PriyamSheta/EmotionClassModel` | FER2013 | 1473 | `fer2013 --csv "$DATA/FER2013/fer2013.csv" --class-map src/evaluation/classification/benchmarks/class_maps/fer_happy_sad.json` |
| `RickyIG/emotion_face_image_classification_v3` | FER+ | 3153 | `fer2013 --csv "$DATA/FER2013/fer2013.csv" --votes "$DATA/FERPlus/fer2013new.csv" --class-map src/evaluation/classification/benchmarks/class_maps/ferplus_ricky.json` |
| `SanketJadhav/PlantDiseaseClassifier-Resnet50` | plantvillage | 10709 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m089/m89-PlantDiseaseClassifier-Resnet50/standardized_classification/annotations.json"` |
| `SriramSridhar78/sriram-car-classifier` | Stanford Cars | 8041 | `parquet_images --shards "$DATA/StanfordCars/data/test-00000-of-00002.parquet" "$DATA/StanfordCars/data/test-00001-of-00002.parquet" --labels label --image-column image --class-map src/evaluation/classification/benchmarks/class_maps/parquet_SriramSridhar78.json` |
| `StephanAkkerman/chart-recognizer` | HVPD Chart Identification Subset (CIS) | 58501 | `hvpd --archive "$DATA/HVPD/CIS.zip"` |
| `Sumsub/Sumsub-ffs-synthetic-1.0_mj_200` | COCO val2017 | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/score_classification/annotations.json"` |
| `Suzana/new-york-tokyo-london` | Streetscapes | 1376 | `released_annotations --annotations "$MODEL/inference/native/indices/187.jsonl"` |
| `Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large` | fer2013 | 3589 | `fer2013 --csv "$DATA/FER2013/fer2013.csv"` |
| `WT-MM/vit-base-blur` | blur_sd21 | 900 | `released_annotations --annotations "$MODEL/result/run_001/standardized_classification/annotations.json"` |
| `Xenova/facial_emotions_image_detection` | Facial Emotion Expressions | 7066 | `released_annotations --annotations "$MODEL/inference/native/indices/173.jsonl"` |
| `Xenova/quickdraw-mobilevit-small` | quickdraw-small | 250000 | `parquet_images --shards "$DATA/quickdraw-small/data/test-00000-of-00001-83a464798a1a0e1d.parquet" --labels label --image-column image` |
| `aalonso-developer/vit-base-patch16-224-in21k-clothing-classifier` | DeepFashion Category and Attribute Prediction Benchmark | 32692 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m112/evaluation/annotations.json"` |
| `akahana/vit-base-cats-vs-dogs` | Cats vs Dogs | 4682 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m154/evaluation/annotations.json"` |
| `angusleung100/bad-anatomy-realism-classifier` | anatomy-classifier | 200 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m144/evaluation/annotations.json"` |
| `apineda88/helloworld_model` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `apple/mobilevit-x-small` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `arize-ai/resnet-50-fashion-mnist-quality-drift` | Fashion-MNIST | 10000 | `released_annotations --annotations "$MODEL/inference/native/indices/197.jsonl"` |
| `atarensi/test_helloworldModel` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `avazquez2/helloWorld` | Dogs vs Cats Redux | 25000 | `released_annotations --annotations "$MODEL/inference/native/indices/176.jsonl"` |
| `cafeai/cafe_style` | cafe_style_classsfication | 250 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m137/evaluation/annotations.json"` |
| `deepmind/vision-perceiver-conv` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `dima806/attractive_faces_celebs_detection` | CelebA | 19962 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m115/evaluation/annotations.json"` |
| `dima806/closed_eyes_image_detection` | Closed Eyes | 4474 | `released_annotations --annotations "$MODEL/inference/native/indices/171.jsonl"` |
| `dima806/face_emotions_image_detection` | Local face emotion images (OAHEGA candidate) | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/score_classification/annotations.json"` |
| `dima806/faces_age_detection` | FairFace | 10954 | `parquet_images --shards "$DATA/FairFace/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet" --labels age --image-column image --class-map src/evaluation/classification/benchmarks/class_maps/parquet_dima806.json` |
| `dima806/medicinal_plants_image_detection` | indian_medicinal | 3680 | `released_annotations --annotations "$MODEL/result/run_001/standardized_classification/annotations.json"` |
| `dima806/traffic_sign_detection` | traffic_signs_tuanai | 9252 | `released_annotations --annotations "$MODEL/result/run_001/native/standardized_classification/annotations.json"` |
| `edadaltocg/resnet18_cifar10` | CIFAR-10 | 10000 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m110/evaluation/annotations.json"` |
| `facebook/convnext-base-224` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/convnext-base-224-22k` | imagenet1k_to22k | 4995 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m100/standardized_classification/annotations.json"` |
| `facebook/convnext-base-224-22k-1k` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/convnextv2-base-22k-224` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/deit-base-distilled-patch16-384` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/deit-small-distilled-patch16-224` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/deit-tiny-distilled-patch16-224` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/dinov2-base-imagenet1k-1-layer` | imagenet1k_val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `farleyknight-org-username/vit-base-mnist` | MNIST | 10000 | `parquet_images --shards "$DATA/mnist/test-00000-of-00001.parquet" --labels label --image-column image` |
| `fbarragan/helloworld_model` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `fxmarty/resnet-tiny-mnist` | MNIST | 10000 | `parquet_images --shards "$DATA/mnist/test-00000-of-00001.parquet" --labels label --image-column image` |
| `gatecitypreservation/architectural_styles` | Architectural Styles | 1175 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m189/full/m189/standardized_classification/annotations.json"` |
| `gerhardien/face-emotion` | FER2013 Jeneral | 5212 | `released_annotations --annotations "$MODEL/inference/native/indices/175.jsonl"` |
| `gianlab/swin-tiny-patch4-window7-224-finetuned-skin-cancer` | HAM10000 | 2003 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m135/evaluation/annotations.json"` |
| `glazzova/body_type` | proxy174 | 36 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m174/full/standardized_classification/annotations.json"` |
| `google/efficientnet-b3` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `google/vit-hybrid-base-bit-384` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `haywoodsloan/ai-image-detector-dev-deploy` | synthraise | 3000 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m095/m95-ai-image-detector-dev-deploy/standardized_classification/annotations.json"` |
| `histai/SPIDER-colorectal-model` | histai/SPIDER-colorectal-model | 13193 | `spider_colorectal --metadata "$DATA/SPIDER-colorectal/SPIDER-colorectal/metadata.json" --split test` |
| `ibombonato/vit-age-classifier` | FairFace | 8417 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m190/full/m190/standardized_classification/annotations.json"` |
| `itorrento/iabditorrentoModel` | Cats vs Dogs | 4682 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m123/evaluation/annotations.json"` |
| `jacoballessio/ai-image-detect-distilled` | defactify | 5625 | `released_annotations --annotations "$MODEL/result/run_001/native/standardized_classification/annotations.json"` |
| `jaranohaal/vit-base-violence-detection` | violence | 1660 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m094/full/run_20261124_121908_200872/evaluation/standardized_classification/annotations.json"` |
| `legekka/AI-Anime-Image-Detector-ViT` | animedl_proxy | 3000 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m076/standardized_classification/annotations.json" --strip-prefix /project/dataset/m76_animedl_test_v1/prepared` |
| `lxyuan/vit-xray-pneumonia-classification` | keremberke/chest-xray-classification | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/score_classification/annotations.json"` |
| `metadome/face_shape_classification` | face_shape | 1000 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m092/full/run_20261124_121811_374431/evaluation/standardized_classification/annotations.json"` |
| `microsoft/beit-base-patch16-224` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `microsoft/beit-large-patch16-224-pt22k-ft22k` | ImageNet overlap (22K) | 49950 | `released_annotations --annotations "$MODEL/inference/native/indices/191.jsonl"` |
| `microsoft/dit-large-finetuned-rvlcdip` | RVL-CDIP | 39999 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m104/evaluation/annotations.json"` |
| `microsoft/swin-base-patch4-window12-384` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `microsoft/swin-large-patch4-window12-384-in22k` | imagenet1k_to22k | 4995 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m085/standardized_classification/annotations.json"` |
| `microsoft/swinv2-base-patch4-window16-256` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `microsoft/swinv2-base-patch4-window8-256` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `microsoft/swinv2-large-patch4-window12-192-22k` | imagenet1k_to22k | 4995 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m086/standardized_classification/annotations.json"` |
| `mperalsapa/helloworld_model` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `mrm8488/convnext-tiny-finetuned-eurosat` | EuroSAT | 27000 | `parquet_images --shards "$DATA/datasets_171_200/eurosat/raw/data/train-00000-of-00001.parquet" --labels label --image-column image` |
| `mrm8488/vit-base-patch16-224_finetuned-kvasirv2-colonoscopy` | Kvasir-v2 | 800 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m157/evaluation/annotations.json"` |
| `nvidia/MambaVision-B-21K` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `nvidia/MambaVision-L3-256-21K` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `nvidia/mit-b2` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `nvidia/mit-b3` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `osanseviero/llama-alpaca-guanaco-vicuna` | Llamastics | 800 | `released_annotations --annotations "$MODEL/inference/native/indices/192.jsonl"` |
| `ozair23/mobilenet_v2_1.0_224-finetuned-plantdisease` | PlantVillage | 10709 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m145/evaluation/annotations.json"` |
| `playrobin/furniture-styles` | interior_3cls | 1047 | `released_annotations --annotations "$MODEL/result/run_001/standardized_classification/annotations.json"` |
| `poumiquel/helloFriendModel` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `prithivMLmods/AI-vs-Deepfake-vs-Real` | AI-vs-Deepfake-vs-Real | 9999 | `parquet_images --shards "$DATA/AI-vs-Deepfake-vs-Real/0000.parquet" "$DATA/AI-vs-Deepfake-vs-Real/0001.parquet" "$DATA/AI-vs-Deepfake-vs-Real/0002.parquet" "$DATA/AI-vs-Deepfake-vs-Real/0003.parquet" --labels label --image-column image` |
| `prithivMLmods/Alphabet-Sign-Language-Detection` | asl-alphabet-test | 780 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m125/evaluation/annotations.json"` |
| `prithivMLmods/Facial-Emotion-Detection-SigLIP2` | OAHEGA | 15453 | `released_annotations --annotations "$MODEL/inference/native/indices/178.jsonl"` |
| `prithivMLmods/MetaCLIP-2-Age-Range-Estimator` | Age Classification | 19016 | `parquet_images --shards "$DATA/datasets_171_200/age_classification/raw/0000.parquet" "$DATA/datasets_171_200/age_classification/raw/0001.parquet" --labels label --image-column image` |
| `prithivMLmods/Realistic-Gender-Classification` | Realistic Portrait Gender | 3200 | `parquet_images --shards "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (1).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (2).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (3).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (4).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (5).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (6).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (7).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (8).parquet" --labels label --image-column image` |
| `prithivMLmods/facial-age-detection` | face_age | 9165 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m099/full/run_20261124_122624_436749/evaluation/standardized_classification/annotations.json"` |
| `prithivMLmods/open-deepfake-detection` | AIGCDetectionBenchmark | 152598 | `image_folders --image-dir "$DATA/AIGCDetectionBenchmark/test" --class-map src/evaluation/classification/benchmarks/class_maps/aigc_open_deepfake.json` |
| `qipchip31/electronic-components-model` | qipchip31/electronic_components | 74 | `parquet_images --shards "$DATA/electronic_components/data/test-00000-of-00001.parquet" --labels label --image-column image` |
| `sgugger/resnet50d` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `skyau/dog-breed-classifier-vit` | Stanford Dogs | 8580 | `parquet_images --shards "$DATA/stanford-dogs/data/test-00000-of-00001.parquet" --labels label --image-column image` |
| `skylord/swin-finetuned-food101` | Food-101 | 25250 | `parquet_images --shards "$DATA/food101/data/validation-00000-of-00003.parquet" "$DATA/food101/data/validation-00001-of-00003.parquet" "$DATA/food101/data/validation-00002-of-00003.parquet" --labels label --image-column image` |
| `small-models-for-glam/historical-illustration-detector` | imagein | 1896 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m083/pytorch_fp32/standardized_classification/annotations.json"` |
| `syntheticbot/clip-face-attribute-classifier` | FairFace | 10954 | `parquet_images --shards "$DATA/FairFace/0.25/"validation*.parquet --labels age gender race --class-map src/evaluation/classification/benchmarks/class_maps/fairface_clip_attributes.json` |
| `therealcyberlord/stanford-car-vit-patch16` | stanford_cars | 8041 | `released_annotations --annotations "$MODEL/result/run_001/standardized_classification/annotations.json"` |
| `timm/convnext_tiny.fb_in22k` | ImageNet overlap (22K) | 49950 | `released_annotations --annotations "$MODEL/inference/native/indices/200.jsonl"` |
| `timm/convnext_tiny.in12k_ft_in1k` | dataset/imagenet1k_val | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/standardized_classification/annotations.json"` |
| `timm/convnextv2_tiny.fcmae_ft_in1k` | dataset/imagenet1k_val | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/standardized_classification/annotations.json"` |
| `timm/csatv2.r512_in1k` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/davit_base.msft_in1k` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/edgenext_small.usi_in1k` | dataset/imagenet1k_val | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/standardized_classification/annotations.json"` |
| `timm/efficientnet_b0.ra_in1k` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/eva02_small_patch14_336.mim_in22k_ft_in1k` | dataset/imagenet1k_val | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/standardized_classification/annotations.json"` |
| `timm/mobilenetv4_conv_small.e2400_r224_in1k` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/mobilenetv4_hybrid_medium.ix_e550_r384_in1k` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/mobilevit_s.cvnets_in1k` | dataset/imagenet1k_val | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/standardized_classification/annotations.json"` |
| `timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k` | imagenet1k_val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/tf_efficientnetv2_s.in21k` | ImageNet overlap (21K) | 49950 | `released_annotations --annotations "$MODEL/inference/native/indices/199.jsonl"` |
| `timm/vgg16.tv_in1k` | imagenet1k_val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/vgg19.tv_in1k` | dataset/imagenet1k_val | 10 | `released_annotations --annotations "$MODEL/result/smoke_001/standardized_classification/annotations.json"` |
| `tonyassi/celebrity-classifier` | celebrity-1000 | 3637 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/full/m117/evaluation/annotations.json"` |
| `tonyassi/vogue-fashion-collection-15` | Vogue Runway | 87547 | `parquet_images --shards "$DATA/datasets_171_200/vogue_runway/raw/data/train-00000-of-00005.parquet" "$DATA/datasets_171_200/vogue_runway/raw/data/train-00001-of-00005.parquet" "$DATA/datasets_171_200/vogue_runway/raw/data/train-00002-of-00005.parquet" "$DATA/datasets_171_200/vogue_runway/raw/data/train-00003-of-00005.parquet" "$DATA/datasets_171_200/vogue_runway/raw/data/train-00004-of-00005.parquet" --labels label --image-column image` |
| `touchtech/fashion-images-gender-age-vit-large-patch16-224-in21k-v2` | fashion_age_proxy | 50 | `released_annotations --annotations "$MODEL/result/mx_full_20261124_01/m090/standardized_classification/annotations.json"` |
| `wasmdashai/vit-face-expression-v1` | fer2013 | 3589 | `fer2013 --csv "$DATA/FER2013/fer2013.csv"` |
| `wesleyacheng/dog-breeds-multiclass-image-classification-with-vit` | Stanford Dogs | 8580 | `parquet_images --shards "$DATA/stanford-dogs/data/test-00000-of-00001.parquet" --labels label --image-column image --class-map src/evaluation/classification/benchmarks/class_maps/parquet_wesleyacheng.json` |
| `yangy50/garbage-classification` | TrashNet | 431 | `trashnet --manifest "$DATA/trashnet/one-indexed-files-notrash_test.txt"` |
