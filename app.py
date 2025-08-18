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

    def generate_content_aware_maze(self, width, height):
        """Generate maze using iterative backtracking algorithm that respects content boundaries"""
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

        print(f"Generating content-aware maze of size: {width}x{height}")

        # Initialize maze with walls (0 = wall, 1 = path)
        maze = np.zeros((height, width), dtype=np.uint8)

        # Scale the content mask to match maze dimensions
        maze_content_mask = cv2.resize(self.content_mask, (width, height))
        _, maze_content_mask = cv2.threshold(
            maze_content_mask, 127, 255, cv2.THRESH_BINARY)

        # Mark content areas as permanent walls in the maze
        for y in range(height):
            for x in range(width):
                if maze_content_mask[y, x] > 0:  # Content area
                    maze[y, x] = 0  # Force to be wall - this will never change

        # Directions: up, right, down, left
        directions = [(-2, 0), (0, 2), (2, 0), (0, -2)]

        def is_valid(x, y):
            return (0 < x < width-1 and 0 < y < height-1 and
                    maze_content_mask[y, x] == 0)  # Not in content area

        def is_path_valid(x, y):
            """Check if we can create a path at this location"""
            return (0 < x < width-1 and 0 < y < height-1 and
                    maze_content_mask[y, x] == 0 and maze[y, x] == 0)

        # Find a valid starting point that's not in content
        start_x, start_y = 1, 1
        for y in range(1, height-1, 2):
            for x in range(1, width-1, 2):
                if is_valid(x, y):
                    start_x, start_y = x, y
                    break
            if is_valid(start_x, start_y):
                break

        # Iterative backtracking using a stack
        stack = []
        maze[start_y, start_x] = 1
        stack.append((start_x, start_y))

        while stack:
            current_x, current_y = stack[-1]

            # Find unvisited neighbors that are not in content areas
            neighbors = []
            random.shuffle(directions)

            for dx, dy in directions:
                nx, ny = current_x + dx, current_y + dy
                if is_path_valid(nx, ny):
                    # Also check the wall between current and next cell
                    wall_x, wall_y = current_x + dx//2, current_y + dy//2
                    if (0 < wall_x < width-1 and 0 < wall_y < height-1 and
                            maze_content_mask[wall_y, wall_x] == 0):
                        neighbors.append((nx, ny, dx, dy))

            if neighbors:
                # Choose a random unvisited neighbor
                nx, ny, dx, dy = random.choice(neighbors)

                # Carve the wall between current cell and next cell (if not content)
                wall_x, wall_y = current_x + dx//2, current_y + dy//2
                if maze_content_mask[wall_y, wall_x] == 0:
                    maze[wall_y, wall_x] = 1
                maze[ny, nx] = 1

                # Add the new cell to the stack
                stack.append((nx, ny))
            else:
                # No unvisited neighbors, backtrack
                stack.pop()

        # Ensure entrance on the left and exit on the right (avoiding content)
        # Find leftmost and rightmost paths that are not blocked by content
        left_paths = []
        right_paths = []

        for y in range(1, height-1, 2):  # Only check odd rows (where paths can be)
            if maze[y, 1] == 1 and maze_content_mask[y, 0] == 0:
                left_paths.append(y)
            if maze[y, width-2] == 1 and maze_content_mask[y, width-1] == 0:
                right_paths.append(y)

        # Create entrance and exit
        if left_paths:
            entrance_y = random.choice(left_paths)
            if maze_content_mask[entrance_y, 0] == 0:
                maze[entrance_y, 0] = 1
        else:
            # Force create an entrance in a valid location
            for y in range(1, height-1, 2):
                if (maze_content_mask[y, 0] == 0 and maze_content_mask[y, 1] == 0):
                    maze[y, 0] = 1
                    maze[y, 1] = 1
                    break

        if right_paths:
            exit_y = random.choice(right_paths)
            if maze_content_mask[exit_y, width-1] == 0:
                maze[exit_y, width-1] = 1
        else:
            # Force create an exit in a valid location
            for y in range(height-2, 0, -2):
                if (maze_content_mask[y, width-1] == 0 and maze_content_mask[y, width-2] == 0):
                    maze[y, width-1] = 1
                    maze[y, width-2] = 1
                    break

        print(f"Content-aware maze generated with paths avoiding image content")
        return maze

    def solve_maze(self, maze):
        """Solve the maze using BFS and return the solution path"""
        height, width = maze.shape

        # Find entrance (leftmost opening)
        entrance = None
        for y in range(height):
            if maze[y, 0] == 1:
                entrance = (0, y)
                break

        # Find exit (rightmost opening)
        exit_point = None
        for y in range(height):
            if maze[y, width-1] == 1:
                exit_point = (width-1, y)
                break

        if not entrance or not exit_point:
            print("Could not find entrance or exit!")
            return []

        print(f"Solving maze: entrance at {entrance}, exit at {exit_point}")

        # BFS to find shortest path
        from collections import deque
        queue = deque([(entrance, [entrance])])
        visited = set([entrance])

        # right, down, left, up
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]

        while queue:
            (x, y), path = queue.popleft()

            if (x, y) == exit_point:
                print(f"Solution found! Path length: {len(path)} steps")
                return path

            for dx, dy in directions:
                nx, ny = x + dx, y + dy

                if (0 <= nx < width and 0 <= ny < height and
                        maze[ny, nx] == 1 and (nx, ny) not in visited):
                    visited.add((nx, ny))
                    queue.append(((nx, ny), path + [(nx, ny)]))

        print("No solution found!")
        return []

    def create_solution_image(self, original_result_array, maze, solution_path, scale):
        """Create an image showing the solution path"""
        # Create a copy of the maze image
        solution_array = original_result_array.copy()

        if not solution_path:
            print("No solution path to draw")
            return Image.fromarray(solution_array)

        print(f"Drawing solution path with {len(solution_path)} points")

        # Draw the solution path in bright red
        for i, (x, y) in enumerate(solution_path):
            # Calculate pixel positions with scaling
            pixel_x1 = int(x * scale)
            pixel_y1 = int(y * scale)
            pixel_x2 = int((x + 1) * scale)
            pixel_y2 = int((y + 1) * scale)

            # Ensure we don't go out of bounds
            pixel_x1 = max(0, min(pixel_x1, solution_array.shape[1]))
            pixel_y1 = max(0, min(pixel_y1, solution_array.shape[0]))
            pixel_x2 = max(0, min(pixel_x2, solution_array.shape[1]))
            pixel_y2 = max(0, min(pixel_y2, solution_array.shape[0]))

            # Draw solution path in bright red
            for py in range(pixel_y1, pixel_y2):
                for px in range(pixel_x1, pixel_x2):
                    if (py < solution_array.shape[0] and px < solution_array.shape[1]):
                        # Only draw solution path if it's safe (respects content boundaries)
                        if self._should_draw_solution_at_pixel(px, py, solution_array):
                            # Bright red for solution
                            solution_array[py, px] = [255, 0, 0]

        # Mark start and end points more prominently
        if solution_path:
            # Start point in green
            start_x, start_y = solution_path[0]
            self._mark_point(solution_array, start_x, start_y,
                             scale, [0, 255, 0])  # Green

            # End point in blue
            end_x, end_y = solution_path[-1]
            self._mark_point(solution_array, end_x, end_y,
                             scale, [0, 0, 255])  # Blue

        return Image.fromarray(solution_array)

    def _mark_point(self, image_array, x, y, scale, color):
        """Mark a specific point with a colored square"""
        # Make the marker slightly larger than regular path
        pixel_x1 = max(0, int(x * scale) - 2)
        pixel_y1 = max(0, int(y * scale) - 2)
        pixel_x2 = min(image_array.shape[1], int((x + 1) * scale) + 2)
        pixel_y2 = min(image_array.shape[0], int((y + 1) * scale) + 2)

        image_array[pixel_y1:pixel_y2, pixel_x1:pixel_x2] = color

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
        # Lower threshold to catch more content (including light colors)
        _, content_mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)

        # Also check for colored pixels (not just grayscale)
        # This helps detect colored logos like yours
        b, g, r = cv2.split(self.original_image)
        color_diff = cv2.absdiff(r, g) + cv2.absdiff(g, b) + cv2.absdiff(b, r)
        _, color_mask = cv2.threshold(color_diff, 10, 255, cv2.THRESH_BINARY)

        # Combine masks to get all content
        content_mask = cv2.bitwise_or(content_mask, color_mask)

        # Apply morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        content_mask = cv2.morphologyEx(content_mask, cv2.MORPH_CLOSE, kernel)
        content_mask = cv2.morphologyEx(content_mask, cv2.MORPH_OPEN, kernel)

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

        # Create improved content mask that detects colored content too
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)

        # Method 1: Detect non-white pixels
        _, mask1 = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)

        # Method 2: Detect colored pixels (helps with cyan logo)
        b, g, r = cv2.split(self.original_image)
        color_diff = cv2.absdiff(r, g) + cv2.absdiff(g, b) + cv2.absdiff(b, r)
        _, mask2 = cv2.threshold(color_diff, 10, 255, cv2.THRESH_BINARY)

        # Combine both masks
        self.content_mask = cv2.bitwise_or(mask1, mask2)

        # Dilate the mask slightly to create a small buffer around content
        kernel = np.ones((5, 5), np.uint8)
        self.content_mask = cv2.dilate(self.content_mask, kernel, iterations=1)

        print("Enhanced content detection for colored logos")

        # Create a content-aware maze for the entire image
        full_maze = self.generate_content_aware_maze(img_width, img_height)
        maze_height, maze_width = full_maze.shape

        print(f"Generated content-aware maze: {maze_width}x{maze_height}")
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

        # Store the maze and scale for solution generation
        self.current_maze = full_maze
        self.current_scale = scale
        self.current_result_array = result_array.copy()

        return Image.fromarray(result_array)

    def generate_solution_image(self):
        """Generate the solution image showing the path from start to end"""
        if not hasattr(self, 'current_maze') or self.current_maze is None:
            print("No maze available for solution generation")
            return None

        # Solve the maze
        solution_path = self.solve_maze(self.current_maze)

        if not solution_path:
            print("Could not solve the maze")
            return None

        # Create solution image
        solution_image = self.create_solution_image(
            self.current_result_array,
            self.current_maze,
            solution_path,
            self.current_scale
        )

        return solution_image

    def _should_draw_maze_wall(self, px, py, result_array):
        """Check if a maze wall should be drawn at this pixel location"""
        # First check if we're within image bounds
        if py >= result_array.shape[0] or px >= result_array.shape[1]:
            return False

        # Check if pixel is white (or close to white) in original image
        pixel_value = result_array[py, px]
        if not np.all(pixel_value > 240):  # Not a white pixel
            return False

        # Check if this pixel is part of content (using the content mask)
        if (hasattr(self, 'content_mask') and self.content_mask is not None and
                py < self.content_mask.shape[0] and px < self.content_mask.shape[1]):
            if self.content_mask[py, px] > 0:  # This pixel contains content
                return False

        # No additional buffer check - the dilated mask already provides buffer
        return True  # Safe to draw maze wall here

    def _should_draw_solution_at_pixel(self, px, py, solution_array):
        """Check if a solution path should be drawn at this pixel location"""
        # Check bounds
        if py >= solution_array.shape[0] or px >= solution_array.shape[1]:
            return False

        # Check if pixel is a maze path (white or black - part of the maze area)
        current_pixel = solution_array[py, px]
        if not (np.all(current_pixel >= [240, 240, 240]) or np.all(current_pixel == [0, 0, 0])):
            return False  # Not a maze area

        # Check if this pixel is part of content (using the content mask)
        if (hasattr(self, 'content_mask') and self.content_mask is not None and
                py < self.content_mask.shape[0] and px < self.content_mask.shape[1]):
            if self.content_mask[py, px] > 0:  # This pixel contains content
                return False

        # No additional buffer check - the dilated mask already provides buffer
        return True  # Safe to draw solution path here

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
    solution_output_path = "maze_solution_output.png"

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

        # Generate solution image
        print("\nGenerating solution path...")
        solution_result = generator.generate_solution_image()
        if solution_result:
            solution_result.save(solution_output_path)
            print(
                f"✓ Solution path generated and saved to {solution_output_path}")
        else:
            print("✗ Failed to generate solution path")

    except Exception as e:
        print(f"✗ Failed to generate surrounding maze: {e}")

    print(f"\nFiles generated:")
    print(f"- {surrounding_output_path} (maze in white areas around image content)")
    print(f"- {solution_output_path} (solution showing path from start to end)")


if __name__ == "__main__":
    main()
