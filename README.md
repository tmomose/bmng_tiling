# Blue Marble Next Generation Tiling for Offline TkinterMapView Visualization

This script creates a database of slippy tile images for use in TkinterMapView
in an offline environment with limited storage space.
To keep the database small, images are saved in JPEG format, and high zoom is
reserved for a particular area of interest. 

The script that performs the following:

1. Download Blue Marble Next Generation images: the medium resolution global image, and the full-resolution partial image that includes our area of interest (in this case, Image number D1, to cover Japan).

2. Slice the images into tiles for use with TkinterMapView. Create tile images for zoom levels 0 to 4 for the entire globe. For zoom levels 5 to 10, create tile images only for a range of latitudes and longitudes covering Japan.

3. Store the tiles in an SQLite database such that it can be accessed by TkinterMapView's standard database schema.

4. Launch a Tk window to display the map in an offline setting.


# Required Python Packages

- requests
- rasterio
- mercantile
- pillow
- numpy
- tkintermapview
- pyshp

