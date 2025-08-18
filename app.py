import cv2
import numpy as np
from PIL import Image, ImageDraw
import random
from collections import deque


class ImageMazeGenerator:
    def __init__(self, image_path, output_path="maze_output.png"):
        self.image_path = image_path
        self.output_path = output_path
        self.original_image = None
        self.mask = None
        self.maze = None

    def load_and_process_image(self):
        """Load image and create mask for white areas"""
        # Load image
        self.original_image = cv2.imread(self.image_path)
        if self.original_image is None:
            raise ValueError(f"Could not load image from {self.image_path}")

        # Convert to RGB for PIL
        self.original_rgb = cv2.cvtColor(
            self.original_image, cv2.COLOR_BGR2RGB)

        # Convert to grayscale
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)

        # Create mask for white/light areas (adjust threshold as needed)
        # Using a slightly lower threshold to capture more white-ish areas
        _, self.mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

        return self.mask

    def find_maze_boundaries(self):
        """Find the bounding box of the white area suitable for maze generation"""
        # Find contours of white areas
        contours, _ = cv2.findContours(
            self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            raise ValueError("No white areas found in image")

        # Find the largest white area
        largest_contour = max(contours, key=cv2.contourArea)

        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)

        # Add some padding and ensure even dimensions for maze generation
        padding = 10
        x = max(0, x + padding)
        y = max(0, y + padding)
        w = min(w - 2*padding, self.original_image.shape[1] - x)
        h = min(h - 2*padding, self.original_image.shape[0] - y)

        # Make dimensions odd for proper maze generation
        if w % 2 == 0:
            w -= 1
        if h % 2 == 0:
            h -= 1

        return x, y, w, h

    def generate_maze(self, width, height):
        """Generate maze using iterative backtracking algorithm"""
        # Reduce maze size for wider, more visible paths
        max_maze_size = 50  # Much smaller for wider paths (was 200)
        if width > max_maze_size or height > max_maze_size:
            # Scale down while maintaining aspect ratio
            scale = min(max_maze_size / width, max_maze_size / height)
            width = int(width * scale)
            height = int(height * scale)

            # Ensure odd dimensions
            if width % 2 == 0:
                width -= 1
            if height % 2 == 0:
                height -= 1

        print(
            f"Generating maze of size: {width}x{height} (optimized for wider paths)")

        # Initialize maze with walls (0 = wall, 1 = path)
        maze = np.zeros((height, width), dtype=np.uint8)

        # Directions: up, right, down, left
        directions = [(-2, 0), (0, 2), (2, 0), (0, -2)]

        def is_valid(x, y):
            return 0 < x < width-1 and 0 < y < height-1

        # Iterative backtracking using a stack
        stack = []
        start_x, start_y = 1, 1
        maze[start_y, start_x] = 1
        stack.append((start_x, start_y))

        while stack:
            current_x, current_y = stack[-1]

            # Find unvisited neighbors
            neighbors = []
            random.shuffle(directions)

            for dx, dy in directions:
                nx, ny = current_x + dx, current_y + dy
                if is_valid(nx, ny) and maze[ny, nx] == 0:
                    neighbors.append((nx, ny, dx, dy))

            if neighbors:
                # Choose a random unvisited neighbor
                nx, ny, dx, dy = random.choice(neighbors)

                # Carve the wall between current cell and next cell
                maze[current_y + dy//2, current_x + dx//2] = 1
                maze[ny, nx] = 1

                # Add the new cell to the stack
                stack.append((nx, ny))
            else:
                # No unvisited neighbors, backtrack
                stack.pop()

        # Ensure entrance on the left and exit on the right
        # Find leftmost and rightmost paths
        left_paths = []
        right_paths = []

        for y in range(1, height-1, 2):  # Only check odd rows (where paths can be)
            if maze[y, 1] == 1:
                left_paths.append(y)
            if maze[y, width-2] == 1:
                right_paths.append(y)

        # Create entrance and exit
        if left_paths:
            entrance_y = random.choice(left_paths)
            maze[entrance_y, 0] = 1
        else:
            # Force create an entrance
            entrance_y = 1
            maze[entrance_y, 0] = 1
            maze[entrance_y, 1] = 1

        if right_paths:
            exit_y = random.choice(right_paths)
            maze[exit_y, width-1] = 1
        else:
            # Force create an exit
            exit_y = height - 2 if (height - 2) % 2 == 1 else height - 3
            maze[exit_y, width-1] = 1
            maze[exit_y, width-2] = 1

        return maze

    def create_maze_overlay(self, maze_x, maze_y, maze_width, maze_height):
        """Create the final image with maze only in white areas"""
        # Generate maze
        maze = self.generate_maze(maze_width, maze_height)
        actual_maze_height, actual_maze_width = maze.shape

        # Create PIL image from original
        result_image = Image.fromarray(self.original_rgb)

        # Calculate scaling to fit the maze in the available space
        scale_x = maze_width / actual_maze_width
        scale_y = maze_height / actual_maze_height
        scale = min(scale_x, scale_y)

        # Center the maze in the available space
        scaled_width = int(actual_maze_width * scale)
        scaled_height = int(actual_maze_height * scale)
        offset_x = maze_x + (maze_width - scaled_width) // 2
        offset_y = maze_y + (maze_height - scaled_height) // 2

        print(f"Scaling maze by factor: {scale:.2f}")
        print(f"Final maze size: {scaled_width}x{scaled_height}")

        # Convert result image to numpy array for pixel-level operations
        result_array = np.array(result_image)

        # Draw maze with scaling, only in white areas
        for y in range(actual_maze_height):
            for x in range(actual_maze_width):
                if maze[y, x] == 0:  # Wall
                    # Calculate pixel positions with scaling
                    pixel_x1 = offset_x + int(x * scale)
                    pixel_y1 = offset_y + int(y * scale)
                    pixel_x2 = offset_x + int((x + 1) * scale)
                    pixel_y2 = offset_y + int((y + 1) * scale)

                    # Only draw walls in the white area (check against mask)
                    for py in range(max(0, pixel_y1), min(result_array.shape[0], pixel_y2)):
                        for px in range(max(0, pixel_x1), min(result_array.shape[1], pixel_x2)):
                            # Check if this pixel is in a white area (using the mask)
                            if (self.mask is not None and
                                py < self.mask.shape[0] and px < self.mask.shape[1] and
                                    self.mask[py, px] == 255):  # White area in mask
                                result_array[py, px] = [0, 0, 0]  # Black wall

        # Convert back to PIL Image
        return Image.fromarray(result_array)

    def find_content_boundaries(self):
        """Find the actual content boundaries (non-white areas) in the image"""
        # Convert to grayscale
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)

        # Create mask for non-white areas (content)
        _, content_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

        # Find contours of content (non-white areas)
        contours, _ = cv2.findContours(
            content_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            # If no content found, use entire image
            return 0, 0, self.original_image.shape[1], self.original_image.shape[0]

        # Get bounding rectangle of all content
        all_contours = np.vstack(contours)
        x, y, w, h = cv2.boundingRect(all_contours)

        print(f"Content found at: x={x}, y={y}, width={w}, height={h}")
        return x, y, w, h

    def create_surrounding_maze(self):
        """Create a single connected maze in the white space around the image content"""
        # Create result image starting from original
        result_array = np.array(self.original_rgb)
        img_height, img_width = result_array.shape[:2]

        # Create content mask to check actual shape (not just bounding box)
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        _, self.content_mask = cv2.threshold(
            gray, 240, 255, cv2.THRESH_BINARY_INV)

        # Create a maze for the entire image
        full_maze = self.generate_maze(img_width, img_height)
        maze_height, maze_width = full_maze.shape

        print(f"Generated full maze: {maze_width}x{maze_height}")
        print(f"Using pixel-level content detection to follow curved borders")

        # Calculate scaling to fit maze to image
        scale_x = img_width / maze_width
        scale_y = img_height / maze_height
        scale = min(scale_x, scale_y)

        # Draw maze but skip the actual content pixels (following the shape)
        for y in range(maze_height):
            for x in range(maze_width):
                if full_maze[y, x] == 0:  # Wall
                    # Calculate pixel positions with scaling
                    pixel_x1 = int(x * scale)
                    pixel_y1 = int(y * scale)
                    pixel_x2 = int((x + 1) * scale)
                    pixel_y2 = int((y + 1) * scale)

                    # Ensure we don't go out of bounds
                    pixel_x1 = max(0, min(pixel_x1, img_width))
                    pixel_y1 = max(0, min(pixel_y1, img_height))
                    pixel_x2 = max(0, min(pixel_x2, img_width))
                    pixel_y2 = max(0, min(pixel_y2, img_height))

                    # Draw walls only in white areas that don't contain content
                    for py in range(pixel_y1, pixel_y2):
                        for px in range(pixel_x1, pixel_x2):
                            if (py < img_height and px < img_width):
                                # Check if this pixel should have a maze wall
                                if self._should_draw_maze_wall(px, py, result_array):
                                    result_array[py, px] = [
                                        0, 0, 0]  # Black wall

        return Image.fromarray(result_array)

    def _should_draw_maze_wall(self, px, py, result_array):
        """Check if a maze wall should be drawn at this pixel location"""
        # Check if pixel is white (or close to white) in original image
        pixel_value = result_array[py, px]
        if not np.all(pixel_value > 240):  # Not a white pixel
            return False

        # Check if this pixel is part of content (using the content mask)
        if (py < self.content_mask.shape[0] and px < self.content_mask.shape[1]):
            if self.content_mask[py, px] > 0:  # This pixel contains content
                return False

        # Check if any nearby pixels contain content (small buffer)
        buffer = 3  # Small buffer to avoid touching the content
        for dy in range(-buffer, buffer + 1):
            for dx in range(-buffer, buffer + 1):
                check_y = py + dy
                check_x = px + dx
                if (0 <= check_y < self.content_mask.shape[0] and
                        0 <= check_x < self.content_mask.shape[1]):
                    if self.content_mask[check_y, check_x] > 0:
                        return False

        return True  # Safe to draw maze wall here

    def _draw_maze_in_area(self, image_array, maze, start_x, start_y, area_width, area_height):
        """Draw maze in a specific area, only in white pixels"""
        maze_height, maze_width = maze.shape

        # Calculate scaling to fit maze in the area
        scale_x = area_width / maze_width
        scale_y = area_height / maze_height
        scale = min(scale_x, scale_y)

        # Draw maze walls only in white areas
        for y in range(maze_height):
            for x in range(maze_width):
                if maze[y, x] == 0:  # Wall
                    # Calculate pixel positions with scaling
                    pixel_x1 = start_x + int(x * scale)
                    pixel_y1 = start_y + int(y * scale)
                    pixel_x2 = start_x + int((x + 1) * scale)
                    pixel_y2 = start_y + int((y + 1) * scale)

                    # Ensure we don't go out of bounds
                    pixel_x1 = max(0, min(pixel_x1, image_array.shape[1]))
                    pixel_y1 = max(0, min(pixel_y1, image_array.shape[0]))
                    pixel_x2 = max(0, min(pixel_x2, image_array.shape[1]))
                    pixel_y2 = max(0, min(pixel_y2, image_array.shape[0]))

                    # Draw walls only in white pixels
                    for py in range(pixel_y1, pixel_y2):
                        for px in range(pixel_x1, pixel_x2):
                            if (py < image_array.shape[0] and px < image_array.shape[1]):
                                # Check if pixel is white (or close to white)
                                pixel_value = image_array[py, px]
                                if np.all(pixel_value > 240):  # White pixel
                                    image_array[py, px] = [
                                        0, 0, 0]  # Black wall

    def create_border_maze(self, border_width=100):
        """Create a maze border around the entire image"""
        # Get original image dimensions
        orig_height, orig_width = self.original_image.shape[:2]

        # Create new image with border
        new_width = orig_width + 2 * border_width
        new_height = orig_height + 2 * border_width

        # Create white background for the new image
        bordered_image = np.ones(
            (new_height, new_width, 3), dtype=np.uint8) * 255

        # Place original image in the center
        bordered_image[border_width:border_width + orig_height,
                       border_width:border_width + orig_width] = self.original_rgb

        # Generate maze for the border areas
        # Top border
        top_maze = self.generate_maze(new_width, border_width)

        # Bottom border
        bottom_maze = self.generate_maze(new_width, border_width)

        # Left border (excluding corners to avoid overlap)
        left_maze = self.generate_maze(border_width, orig_height)

        # Right border (excluding corners to avoid overlap)
        right_maze = self.generate_maze(border_width, orig_height)

        print(f"Creating border maze around image")
        print(f"Original size: {orig_width}x{orig_height}")
        print(f"New size with border: {new_width}x{new_height}")

        # Draw mazes in border areas
        self._draw_maze_section(bordered_image, top_maze,
                                0, 0, new_width, border_width)
        self._draw_maze_section(bordered_image, bottom_maze, 0,
                                border_width + orig_height, new_width, border_width)
        self._draw_maze_section(bordered_image, left_maze,
                                0, border_width, border_width, orig_height)
        self._draw_maze_section(bordered_image, right_maze, border_width +
                                orig_width, border_width, border_width, orig_height)

        return Image.fromarray(bordered_image)

    def _draw_maze_section(self, image_array, maze, start_x, start_y, section_width, section_height):
        """Helper method to draw a maze section on the image"""
        maze_height, maze_width = maze.shape

        # Calculate scaling
        scale_x = section_width / maze_width
        scale_y = section_height / maze_height
        scale = min(scale_x, scale_y)

        # Draw the maze
        for y in range(maze_height):
            for x in range(maze_width):
                if maze[y, x] == 0:  # Wall
                    # Calculate pixel positions with scaling
                    pixel_x1 = start_x + int(x * scale)
                    pixel_y1 = start_y + int(y * scale)
                    pixel_x2 = start_x + int((x + 1) * scale)
                    pixel_y2 = start_y + int((y + 1) * scale)

                    # Ensure we don't go out of bounds
                    pixel_x1 = max(0, min(pixel_x1, image_array.shape[1] - 1))
                    pixel_y1 = max(0, min(pixel_y1, image_array.shape[0] - 1))
                    pixel_x2 = max(0, min(pixel_x2, image_array.shape[1]))
                    pixel_y2 = max(0, min(pixel_y2, image_array.shape[0]))

                    # Draw black wall
                    image_array[pixel_y1:pixel_y2,
                                pixel_x1:pixel_x2] = [0, 0, 0]

    def generate_maze_in_image(self):
        """Main function to generate maze in the image"""
        try:
            # Load and process image
            self.load_and_process_image()

            # Find maze boundaries
            maze_x, maze_y, maze_width, maze_height = self.find_maze_boundaries()

            print(
                f"Maze area: {maze_width}x{maze_height} at position ({maze_x}, {maze_y})")

            # Create maze overlay
            result_image = self.create_maze_overlay(
                maze_x, maze_y, maze_width, maze_height)

            # Save result
            result_image.save(self.output_path)
            print(f"Maze generated and saved to {self.output_path}")

            return result_image

        except Exception as e:
            print(f"Error generating maze: {str(e)}")
            return None


def main():
    """Example usage"""
    # You can modify these parameters
    input_image_path = "input_image.png"  # Change this to your image path
    output_image_path = "maze_output.png"
    surrounding_output_path = "maze_surrounding_output.png"

    # Create maze generator
    generator = ImageMazeGenerator(input_image_path, output_image_path)

    print("Generating maze in white space around the image content...")

    try:
        # Load and process the image
        generator.load_and_process_image()

        # Generate maze in surrounding white areas
        result = generator.create_surrounding_maze()
        result.save(surrounding_output_path)
        print(
            f"✓ Surrounding maze generated and saved to {surrounding_output_path}")

    except Exception as e:
        print(f"✗ Failed to generate surrounding maze: {e}")

    print(f"\nFile generated:")
    print(f"- {surrounding_output_path} (maze in white areas around image content)")


if __name__ == "__main__":
    main()
