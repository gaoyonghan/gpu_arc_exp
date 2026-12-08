from src.lineages.mask_generation.prompted_image_segmentation.components.loaders import ModelBundle
class TextGuidedLoader:
    def load(self,record,model_path,runtime,runtime_config,output_dir):
        from .predictors import GoldPredictor, FalconPredictor
        bundle=ModelBundle(record,model_path,runtime,runtime_config,output_dir)
        try:
            factories={"gold":GoldPredictor,"falcon":FalconPredictor}
            bundle.predictor=factories[bundle.spec["backend"]](bundle,bundle.resources)
            return bundle
        except Exception:
            bundle.close()
            raise
