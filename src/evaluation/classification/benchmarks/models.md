# 分类模型的 GT 转换

从项目根目录运行 `python -m src.evaluation.classification.benchmarks.<模块名>`，使用表中参数，并加上 `--output <GT 路径>`。`DATA` 指向原始数据集的存放目录。样本数对应表中选择的划分。

| 模型 | 数据集 | 样本数 | 模块名和参数 |
|---|---|---:|---|
| `Ahmed9275/Vit-Cifar100` | CIFAR-100 | 10000 | `cifar100 --shards "$DATA/datasets_171_200/cifar100/raw/cifar100/"test*.parquet` |
| `Anzhc/Race-Classification-FairFace-YOLOv8` | FairFace | 10954 | `fairface --shards "$DATA/FairFace/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet" --labels race` |
| `Bombek1/ai-image-detector-siglip-dinov2` | AIGCDetectionBenchmark | 152598 | `aigc_detection_benchmark --image-dir "$DATA/AIGCDetectionBenchmark/test" --real-class-id 0` |
| `Diginsa/Plant-Disease-Detection-Project` | plantvillage | 10709 | `plantvillage --split-file "$DATA/PlantVillage/splits/color_test.txt"` |
| `ENOT-AutoDL/imagenet-benchmark` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `Hemant201/hmansukhaniModel` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `JuanMa360/room-classifier` | house-rooms | 5250 | `house_rooms --image-dir "$DATA/house-rooms/House_Room_Dataset"` |
| `MBZUAI/swiftformer-xs` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `Marcblanes/iabdmarcblanes_model` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `PriyamSheta/EmotionClassModel` | FER2013 | 1473 | `fer2013 --csv "$DATA/FER2013/fer2013.csv" --happy-sad` |
| `RickyIG/emotion_face_image_classification_v3` | FER+ | 3153 | `ferplus --csv "$DATA/FER2013/fer2013.csv" --votes "$DATA/FERPlus/fer2013new.csv"` |
| `SanketJadhav/PlantDiseaseClassifier-Resnet50` | plantvillage | 10709 | `plantvillage --split-file "$DATA/PlantVillage/splits/color_test.txt"` |
| `SriramSridhar78/sriram-car-classifier` | Stanford Cars | 8041 | `stanford_cars --shards "$DATA/StanfordCars/data/test-00000-of-00002.parquet" "$DATA/StanfordCars/data/test-00001-of-00002.parquet"` |
| `StephanAkkerman/chart-recognizer` | HVPD Chart Identification Subset (CIS) | 58501 | `hvpd --archive "$DATA/HVPD/CIS.zip"` |
| `Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large` | fer2013 | 3589 | `fer2013 --csv "$DATA/FER2013/fer2013.csv"` |
| `Xenova/quickdraw-mobilevit-small` | quickdraw-small | 250000 | `quickdraw_small --shards "$DATA/quickdraw-small/data/test-00000-of-00001-83a464798a1a0e1d.parquet"` |
| `apineda88/helloworld_model` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `apple/mobilevit-x-small` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `atarensi/test_helloworldModel` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `deepmind/vision-perceiver-conv` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `dima806/faces_age_detection` | FairFace | 10954 | `fairface --shards "$DATA/FairFace/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet" --labels age_groups` |
| `facebook/convnext-base-224` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/convnext-base-224-22k-1k` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/convnextv2-base-22k-224` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/deit-base-distilled-patch16-384` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/deit-small-distilled-patch16-224` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/deit-tiny-distilled-patch16-224` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `facebook/dinov2-base-imagenet1k-1-layer` | imagenet1k_val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `farleyknight-org-username/vit-base-mnist` | MNIST | 10000 | `mnist --shards "$DATA/mnist/test-00000-of-00001.parquet"` |
| `fbarragan/helloworld_model` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `fxmarty/resnet-tiny-mnist` | MNIST | 10000 | `mnist --shards "$DATA/mnist/test-00000-of-00001.parquet"` |
| `google/efficientnet-b3` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `google/vit-hybrid-base-bit-384` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `histai/SPIDER-colorectal-model` | histai/SPIDER-colorectal-model | 13193 | `spider_colorectal --metadata "$DATA/SPIDER-colorectal/SPIDER-colorectal/metadata.json" --split test` |
| `microsoft/beit-base-patch16-224` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `microsoft/swin-base-patch4-window12-384` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `microsoft/swinv2-base-patch4-window16-256` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `microsoft/swinv2-base-patch4-window8-256` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `mperalsapa/helloworld_model` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `mrm8488/convnext-tiny-finetuned-eurosat` | EuroSAT | 27000 | `eurosat --shards "$DATA/datasets_171_200/eurosat/raw/data/train-00000-of-00001.parquet"` |
| `nvidia/MambaVision-B-21K` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `nvidia/MambaVision-L3-256-21K` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `nvidia/mit-b2` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `nvidia/mit-b3` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `ozair23/mobilenet_v2_1.0_224-finetuned-plantdisease` | PlantVillage | 10709 | `plantvillage --split-file "$DATA/PlantVillage/splits/color_test.txt"` |
| `poumiquel/helloFriendModel` | oxford_pets | 3669 | `oxford_pets --split-file "$DATA/The_Oxford_IIIT_Pet_Dataset/oxford-iiit-pet/annotations/test.txt"` |
| `prithivMLmods/AI-vs-Deepfake-vs-Real` | AI-vs-Deepfake-vs-Real | 9999 | `ai_vs_deepfake_vs_real --shards "$DATA/AI-vs-Deepfake-vs-Real/0000.parquet" "$DATA/AI-vs-Deepfake-vs-Real/0001.parquet" "$DATA/AI-vs-Deepfake-vs-Real/0002.parquet" "$DATA/AI-vs-Deepfake-vs-Real/0003.parquet"` |
| `prithivMLmods/MetaCLIP-2-Age-Range-Estimator` | Age Classification | 19016 | `age_classification --shards "$DATA/datasets_171_200/age_classification/raw/0000.parquet" "$DATA/datasets_171_200/age_classification/raw/0001.parquet"` |
| `prithivMLmods/Realistic-Gender-Classification` | Realistic Portrait Gender | 3200 | `realistic_portrait_gender --shards "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (1).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (2).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (3).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (4).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (5).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (6).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (7).parquet" "$DATA/datasets_171_200/portrait_gender/raw/dataset/Realistic-Portrait-Gender-Train (8).parquet"` |
| `prithivMLmods/open-deepfake-detection` | AIGCDetectionBenchmark | 152598 | `aigc_detection_benchmark --image-dir "$DATA/AIGCDetectionBenchmark/test" --real-class-id 1` |
| `qipchip31/electronic-components-model` | qipchip31/electronic_components | 74 | `electronic_components --shards "$DATA/electronic_components/data/test-00000-of-00001.parquet"` |
| `sgugger/resnet50d` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `skyau/dog-breed-classifier-vit` | Stanford Dogs | 8580 | `stanford_dogs --shards "$DATA/stanford-dogs/data/test-00000-of-00001.parquet"` |
| `skylord/swin-finetuned-food101` | Food-101 | 25250 | `food101 --shards "$DATA/food101/data/validation-00000-of-00003.parquet" "$DATA/food101/data/validation-00001-of-00003.parquet" "$DATA/food101/data/validation-00002-of-00003.parquet"` |
| `syntheticbot/clip-face-attribute-classifier` | FairFace | 10954 | `fairface --shards "$DATA/FairFace/0.25/"validation*.parquet --labels attributes` |
| `timm/csatv2.r512_in1k` | ImageNet-1K | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/davit_base.msft_in1k` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/efficientnet_b0.ra_in1k` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | ImageNet-1K val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/mobilenetv4_conv_small.e2400_r224_in1k` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/mobilenetv4_hybrid_medium.ix_e550_r384_in1k` | imagenet | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k` | imagenet1k_val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `timm/vgg16.tv_in1k` | imagenet1k_val | 50000 | `imagenet1k --labels-csv "$DATA/ImageNet-1K/LOC_val_solution.csv" --synset-mapping "$DATA/ImageNet-1K/LOC_synset_mapping.txt"` |
| `tonyassi/vogue-fashion-collection-15` | Vogue Runway | 87547 | `vogue_runway --shards "$DATA/datasets_171_200/vogue_runway/raw/data/train-00000-of-00005.parquet" "$DATA/datasets_171_200/vogue_runway/raw/data/train-00001-of-00005.parquet" "$DATA/datasets_171_200/vogue_runway/raw/data/train-00002-of-00005.parquet" "$DATA/datasets_171_200/vogue_runway/raw/data/train-00003-of-00005.parquet" "$DATA/datasets_171_200/vogue_runway/raw/data/train-00004-of-00005.parquet"` |
| `wasmdashai/vit-face-expression-v1` | fer2013 | 3589 | `fer2013 --csv "$DATA/FER2013/fer2013.csv"` |
| `wesleyacheng/dog-breeds-multiclass-image-classification-with-vit` | Stanford Dogs | 8580 | `stanford_dogs --shards "$DATA/stanford-dogs/data/test-00000-of-00001.parquet" --labels wesleyacheng` |
| `yangy50/garbage-classification` | TrashNet | 431 | `trashnet --manifest "$DATA/trashnet/one-indexed-files-notrash_test.txt"` |

## 待补原始标注转换

以下模型尚未验证从原始数据重建对应的样本划分和类别编号。

| 模型 | 数据集 |
|---|---|
| `CynthiaCR/emotions_classifier` | FastJobs/Visual_Emotional_Analysis |
| `DrishtiSharma/finetuned-ViT-human-action-recognition-v1` | har_test |
| `HHousen/household-rooms` | MIT Indoor67 |
| `LH-Tech-AI/GyroScope` | ImageNet-1K val × 4 rotations |
| `LishaV01/agriculture-crop-disease-detection` | FC45DHLpd |
| `Modotte/AIRealNet` | OpenFake |
| `NYUAD-ComNets/NYUAD_AI-generated_images_detector` | Synthbuster + RAISE |
| `Pavarissy/ConvNextV2-large-DogBreed` | Udacity dogImages/test |
| `Sumsub/Sumsub-ffs-synthetic-1.0_mj_200` | COCO val2017 |
| `Suzana/new-york-tokyo-london` | Streetscapes |
| `WT-MM/vit-base-blur` | blur_sd21 |
| `Xenova/facial_emotions_image_detection` | Facial Emotion Expressions |
| `aalonso-developer/vit-base-patch16-224-in21k-clothing-classifier` | DeepFashion Category and Attribute Prediction Benchmark |
| `akahana/vit-base-cats-vs-dogs` | Cats vs Dogs |
| `angusleung100/bad-anatomy-realism-classifier` | anatomy-classifier |
| `arize-ai/resnet-50-fashion-mnist-quality-drift` | Fashion-MNIST |
| `avazquez2/helloWorld` | Dogs vs Cats Redux |
| `cafeai/cafe_style` | cafe_style_classsfication |
| `dima806/attractive_faces_celebs_detection` | CelebA |
| `dima806/closed_eyes_image_detection` | Closed Eyes |
| `dima806/face_emotions_image_detection` | Local face emotion images (OAHEGA candidate) |
| `dima806/medicinal_plants_image_detection` | indian_medicinal |
| `dima806/traffic_sign_detection` | traffic_signs_tuanai |
| `edadaltocg/resnet18_cifar10` | CIFAR-10 |
| `facebook/convnext-base-224-22k` | imagenet1k_to22k |
| `gatecitypreservation/architectural_styles` | Architectural Styles |
| `gerhardien/face-emotion` | FER2013 Jeneral |
| `gianlab/swin-tiny-patch4-window7-224-finetuned-skin-cancer` | HAM10000 |
| `glazzova/body_type` | proxy174 |
| `haywoodsloan/ai-image-detector-dev-deploy` | synthraise |
| `ibombonato/vit-age-classifier` | FairFace |
| `itorrento/iabditorrentoModel` | Cats vs Dogs |
| `jacoballessio/ai-image-detect-distilled` | defactify |
| `jaranohaal/vit-base-violence-detection` | violence |
| `legekka/AI-Anime-Image-Detector-ViT` | animedl_proxy |
| `lxyuan/vit-xray-pneumonia-classification` | keremberke/chest-xray-classification |
| `metadome/face_shape_classification` | face_shape |
| `microsoft/beit-large-patch16-224-pt22k-ft22k` | ImageNet overlap (22K) |
| `microsoft/dit-large-finetuned-rvlcdip` | RVL-CDIP |
| `microsoft/swin-large-patch4-window12-384-in22k` | imagenet1k_to22k |
| `microsoft/swinv2-large-patch4-window12-192-22k` | imagenet1k_to22k |
| `mrm8488/vit-base-patch16-224_finetuned-kvasirv2-colonoscopy` | Kvasir-v2 |
| `osanseviero/llama-alpaca-guanaco-vicuna` | Llamastics |
| `playrobin/furniture-styles` | interior_3cls |
| `prithivMLmods/Alphabet-Sign-Language-Detection` | asl-alphabet-test |
| `prithivMLmods/Facial-Emotion-Detection-SigLIP2` | OAHEGA |
| `prithivMLmods/facial-age-detection` | face_age |
| `small-models-for-glam/historical-illustration-detector` | imagein |
| `therealcyberlord/stanford-car-vit-patch16` | stanford_cars |
| `timm/convnext_tiny.fb_in22k` | ImageNet overlap (22K) |
| `timm/convnext_tiny.in12k_ft_in1k` | dataset/imagenet1k_val |
| `timm/convnextv2_tiny.fcmae_ft_in1k` | dataset/imagenet1k_val |
| `timm/edgenext_small.usi_in1k` | dataset/imagenet1k_val |
| `timm/eva02_small_patch14_336.mim_in22k_ft_in1k` | dataset/imagenet1k_val |
| `timm/mobilevit_s.cvnets_in1k` | dataset/imagenet1k_val |
| `timm/tf_efficientnetv2_s.in21k` | ImageNet overlap (21K) |
| `timm/vgg19.tv_in1k` | dataset/imagenet1k_val |
| `tonyassi/celebrity-classifier` | celebrity-1000 |
| `touchtech/fashion-images-gender-age-vit-large-patch16-224-in21k-v2` | fashion_age_proxy |
