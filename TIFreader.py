import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import tifffile


class TIFreader:
    """
    This class reads a multi-frame RGB raster (TIF) file into raw numpy arrays.
    This class should be instantiated with a path to a 'ThorImageCam' TIF output *directory* (creates one per capture).
    
    It provides a getter for individual arrays in one RGB colour (defaults to green), accessed:
    TIFreader.get_raster(frame, RGB)  ->  TIFreader.get_raster(1, 'red')  or  TIFreader.get_raster(0)
    
    It exposes member data for:
    - number of frames, accessed: TIFreader.n_frames
    - capture duration, accessed: TIFreader.duration
    - image width in px, accessed: TIFreader.image_width_px
    - image height in px, accessed: TIFreader.image_height_px
    """
    
    
    def __file__(self, ext: str) -> str: return str(list(self.TIFF_output_directory.glob(f"*.{ext}"))[0])
    
    
    def __init__(self, TIFF_output_directory: str) -> None:
        """
        Selects the multi-frame RGB raster '.tid' file from the supplied directory.
        Reads each raster into a private data structure called '_rasters' (getter provided below).
        Selects the metadata '.json' file and reads the framecount, capture duration, and image size (px) into public
        variables.
        """
        self.TIFF_output_directory: Path = Path(TIFF_output_directory)
        
        # read the rasters into a private dictionary (getter provided below)
        self._rasters: dict = self._read_binary_file(self.__file__('tid'))
        
        # read the json metadata into public variables
        self.image_width_px, self.image_height_px, self.n_frames, self.duration = self._read_json_file(self.__file__('json'))
        
        return
    
    
    def _read_binary_file(self, tid_path: str) -> dict:
        """
        The 'ThorImageCam' programme supplied by ThorLabs can save raw pixel data in the 'TIF' (.tif) format.
    
        Stangely, this programme actually saves two files, a small '.tif' file containing metadata, and a large 
        '.tid' file containing the image rasters and metadata. The '.tid' file can be read directly by the 
        'tifffile' python package (although the '.tif' cannot).
        
        Read this '.tid' file into 3D arrays (frame, image_x, image_y) keyed by colour channel (RGB).
        """
        with tifffile.TiffFile(tid_path) as tif:
            image_data = tif.asarray()  # 4D, (frames, pixels_y, pixels_x, channel)
        
        return {"red": image_data[:, :, :, 0], "green": image_data[:, :, :, 1], "blue": image_data[:, :, :, 2]}
        
    
    def _read_json_file(self, json_path: str) -> tuple:
        """
        Read the accompanying Experiment.json to find: capture duration, number of frames, pixel height, pixel width.
        """
        with open(json_path) as f:
            params = json.load(f)

        pixel_x = params["Settings"][0]["Setting"]["Right"] - params["Settings"][0]["Setting"]["Left"]
        pixel_y = params["Settings"][0]["Setting"]["Bottom"] - params["Settings"][0]["Setting"]["Top"]
        n_frames = params["Settings"][2]["Setting"]["Frames"]
        duration = params["Settings"][2]["Setting"]["Duration"]
        
        return pixel_x, pixel_y, n_frames, duration
    

    def _clip_outer_perimeter(self, raster: np.ndarray, reduce_area_to: float) -> np.ndarray:
        """
        Clip a raster to a percentage of its total area while keeping the image centred.
        This may be useful if the image experiences a fisheye effect.
        """
        reduction = raster.shape - (np.sqrt(reduce_area_to) * np.asarray(raster.shape))  # how many pixels in x and y to remove
        reduction_in_x, reduction_in_y = np.round(reduction / 2).astype(int)  # rounded to an even number so the removal is centred
        
        return raster[reduction_in_x:-reduction_in_x, reduction_in_y:-reduction_in_y]
    
    
    def get_raster(self, frame: int, reduce_area_to: float = 1, RGB: str = 'green') -> np.ndarray:
        """
        Getter for individual images.
        Includes an option to symmetrically trim the image to a requested fraction of the original area.
        Cast the requested raster to numpy.ndarray and return.
        """
        raster = np.asarray(self._rasters[RGB][frame])
        
        if reduce_area_to >= 1:
            return raster
        else:
            return self._clip_outer_perimeter(raster, reduce_area_to)    


    def plot_raster(self, frame: int = 0, reduce_area_to: float = 1, RGB: str = 'green', raster: np.ndarray = None, title: str = None) -> plt.Axes:
        """
        Use matplotlib imshow to plot an individual image.
        """
        if raster is None:
            raster = self.get_raster(frame, reduce_area_to, RGB)
        
        # choose a colour map and scale it to the raster's value range
        cmap = {"green": "Greens", "red": "Reds", "blue": "Blues"}[RGB]
        vmin, vmax = np.percentile(raster, (1, 99))
    
        _, ax = plt.subplots(figsize=(8, 6))
        
        im = ax.imshow(raster, cmap=cmap, vmin=vmin, vmax=vmax)
        
        plt.colorbar(im, ax=ax, label="Intensity (ADU 16-bit)")

        if title is None:
            title = f"Colour channel: {RGB}, Frame: {1+frame}/{self.n_frames}"
        ax.set_title(title)
            
        ax.axis("off")
        plt.tight_layout()
        
        return ax


#############################################################


def demo():
    pixel_data = TIFreader("../images_12_11/pixel_measurement_calibration/F4_square_lattice_tif_261112_161304_355")
    frame = np.random.randrange(0, pixel_data.n_frames)
    pixel_data.plot_raster(frame=frame) # defaults to green
    pixel_data.plot_raster(frame=frame, RGB="red")
    pixel_data.plot_raster(frame=frame, RGB="blue")
    plt.show()
    print(pixel_data.get_raster(frame=frame).shape, pixel_data.get_raster(frame=frame).dtype)


if __name__ == "__main__":
    demo()