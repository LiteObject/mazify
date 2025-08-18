# Mazify

Ever wanted to turn your logo or image into an actual maze? That's exactly what this does.

I built this because I thought it would be cool to generate mazes around images, especially logos. The maze wraps around the actual shape of your image content instead of just making a boring square border.

## What it does

Drop in any image with some white space around it, and you'll get a proper maze that follows the curves and edges of your content. Perfect for:

- Making your logo more interesting
- Creating unique business cards or letterheads  
- Just having fun with maze generation
- Giving people something to actually solve

## Quick start

```bash
pip install -r requirements.txt
python app.py
```

Make sure you have an `input_image.png` file in the directory. The maze will be saved as `maze_surrounding_output.png`.

## How it works

The code detects the actual content in your image (not just a bounding box) and generates a real solvable maze in all the white space around it. Uses iterative backtracking for maze generation, so you get proper paths with one solution from entrance to exit.

The maze resolution is tuned to create paths that are actually followable - not those tiny unusable mazes you sometimes see.

## Requirements

- Python 3.7+
- OpenCV
- PIL/Pillow  
- NumPy

## Example

Works great with logos, especially ones with interesting shapes. The maze will hug the contours of whatever content you throw at it.

---

*Part of the LiteObject collection*