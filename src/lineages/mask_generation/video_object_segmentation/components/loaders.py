from src.lineages.mask_generation.prompted_image_segmentation.components.loaders import ModelBundle
class VideoObjectLoader:
    def load(self,record,model_path,runtime,runtime_config,output_dir):
        from .predictors import VideoPredictor
        bundle=ModelBundle(record,model_path,runtime,runtime_config,output_dir)
        try:
            bundle.predictor=VideoPredictor(bundle,bundle.resources)
            return bundle
        except Exception:
            bundle.close()
            raise
