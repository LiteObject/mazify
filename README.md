# Mazify

Ever wanted to turn your logo or image into an actual maze? That's exactly what this does.

I built this because I thought it would be cool to generate mazes around images, especially logos. The maze wraps around the actual shape of your image content instead of just making a boring square border.

## What it does

Drop in any image with some white space around it, and you'll get:

1. **A proper maze** that follows the curves and edges of your content  
2. **A solution path** showing how to solve the maze from start to finish

Perfect for:

- Making your logo more interesting
- Creating unique business cards or letterheads  
- Just having fun with maze generation
- Giving people something to actually solve (with the solution for verification!)

## Quick start

```bash
pip install -r requirements.txt
python app.py
```

Make sure you have an `input_image.png` file in the directory. Two files will be generated:
- `maze_surrounding_output.png` - The maze wrapping around your image
- `maze_solution_output.png` - The same maze with the solution path highlighted in red

## How it works

The code detects the actual content in your image using advanced content detection that works with both grayscale and colored content (perfect for colored logos). It then generates a real solvable maze in all the white space around it, ensuring the maze paths navigate around your content rather than cutting through it.

Key features:
- **Content-aware pathfinding**: Solution paths properly go around your logo/image instead of through it
- **Enhanced content detection**: Works with colored logos and complex shapes, not just black/white content
- **Iterative backtracking**: Creates proper mazes with guaranteed solutions
- **Optimized path width**: Tuned to create paths that are actually followable
- **Curved boundary following**: Hugs the exact contours of your content for tight, professional-looking results

## Requirements

- Python 3.7+
- OpenCV (`pip install opencv-python`)
- PIL/Pillow (`pip install pillow`)
- NumPy (`pip install numpy`)

## Example

Works great with logos, especially ones with interesting shapes and colors. The maze will hug the contours of whatever content you throw at it, and the solution will show you exactly how to navigate around your logo from entrance to exit.

---

*Part of the LiteObject collection*