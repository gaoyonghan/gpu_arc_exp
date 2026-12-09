"""Convert fc45dhlpd class directories to classification GT."""

from ..ground_truth import convert_class_folders

CLASS_NAMES = (
    "Cashew leaf miner",
    "Cashew red rust",
    "Cassava brown spot",
    "Cassava mosaic",
    "Chili Healthy Leaf",
    "Chilli Nutrition Deficiency",
    "Chilli White spot",
    "Citrus Black spot",
    "Citrus Healthy",
    "Citrus canker",
    "Cotton Bacterial Blight",
    "Cotton Curl Virus",
    "Cotton Healthy Leaf",
    "Grape___Black_rot",
    "Grape___Leaf_blight",
    "Grape___healthy",
    "Groundnut healthy leaf",
    "Groundnut late leaf spot",
    "Groundnut nutrition deficiency",
    "Maize leaf spot",
    "Maize streak virus",
    "Papaya BacterialSpot",
    "Papaya Healthy",
    "Papaya RingSpot",
    "Potato Early_Blight",
    "Potato Healthy",
    "Potato Late_Blight",
    "Rice___Brown_Spot",
    "Rice___Healthy",
    "Rice___Leaf_Blast",
    "Soyabean Caterpillar",
    "Soyabean Diabrotica speciosa",
    "Soyabean Healthy",
    "Sugarcane Brown Spot",
    "Sugarcane Grassy shoot",
    "Sugarcane Healthy Leaves",
    "Wheat___Brown_Rust",
    "Wheat___Healthy",
    "Wheat___Yellow_Rust",
    "healthy_cashew",
    "healthy_cassava",
    "healthy_maize",
    "healthy_tomato",
    "leaf blight_tomato",
    "septoria leaf spot_tomato",
)


def main():
    convert_class_folders(__doc__, CLASS_NAMES)


if __name__ == "__main__":
    main()
