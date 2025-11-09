import cv2
import numpy as np
import math
import warnings
from PIL import Image, ImageTk

from bsTree import *
from Path import *
import heapq
import math
# from Queue import Queue


class path_planner:
	def __init__(self,graphics):
		self.graphics = graphics
		# self.graphics.scale = 400 #half pixel number on canvas, the map should be 800 x 800
		# self.graphics.environment.robots[0].set_bot_size(body_cm = 2*self.inflation_radius)
		#self.graphics.environment.width/height = 2

		self.costmap = self.graphics.map
		self.map_width = self.costmap.map_width
		self.map_height = self.costmap.map_height

		self._init_path_img()
		self.path = Path()

	
		self.set_start(world_x = 0, world_y = 0)
		self.set_goal(world_x = 100.0, world_y = 200.0, world_theta = .0)

		self.plan_path()
		self._show_path()


	def set_start(self, world_x = 0, world_y = 0, world_theta = 0):
		self.start_state_map = Pose()
		map_i, map_j = self.world2map(world_x,world_y)
		print("Start with %d, %d on map"%(map_i,map_j))
		self.start_state_map.set_pose(map_i,map_j,world_theta)


	def set_goal(self, world_x, world_y, world_theta = 0):
		self.goal_state_map = Pose()
		map_i, map_j = self.world2map(world_x, world_y)
		print ("our new goal is %d, %d on map"%(map_i,map_j))
		self.goal_state_map.set_pose(map_i, map_j, world_theta)


	#convert a point a map to the actual world position
	def map2world(self,map_i,map_j):
		world_x = -self.graphics.environment.width/2*self.graphics.scale + map_j
		world_y = self.graphics.environment.height/2*self.graphics.scale - map_i
		return world_x, world_y

	#convert a point in world coordinate to map pixel
	def world2map(self,world_x,world_y):
		map_i = int(self.graphics.environment.width/2*self.graphics.scale - world_y)
		map_j = int(self.graphics.environment.height/2*self.graphics.scale + world_x)
		if(map_i<0 or map_i>=self.map_width or map_j<0 or map_j>=self.map_height):
			warnings.warn("Pose %f, %f outside the current map limit"%(world_x,world_y))

		if(map_i<0):
			map_i=int(0)
		elif(map_i>=self.map_width):
			map_i=self.map_width-int(1)

		if(map_j<0):
			map_j=int(0)
		elif(map_j>=self.map_height):
			map_j=self.map_height-int(1)

		return map_i, map_j

	def _init_path_img(self):
		self.map_img_np = 255*np.ones((int(self.map_width),int(self.map_height),4),dtype = np.int16)
		# self.map_img_np[0:-1][0:-1][3] = 0
		self.map_img_np[:,:,3] = 0

	def _show_path(self):
		for pose in self.path.poses:
			map_i = pose.map_i
			map_j = pose.map_j 
			self.map_img_np[map_i][map_j][1] =0
			self.map_img_np[map_i][map_j][2] =0
			self.map_img_np[map_i][map_j][3] =255

		self.path_img=Image.frombytes('RGBA', (self.map_img_np.shape[1],self.map_img_np.shape[0]), self.map_img_np.astype('b').tostring())
		self.graphics.draw_path(self.path_img)

		# If you want to save the path as an image, un-comment the following line:
		# self.path_img.save('Log\path_img.png')
		
		# If you want to output an image of map and path, un-comment the following two lines
		# self.path_img = toimage(self.map_img_np)
		# self.path_img.show()

	def plan_path(self):

		# The major program you are going to write!
		
		# The following simply demo that how you can add pose to path
		self.path.clear_path()

		# Create full-size grid maps
		distance_map = np.full((self.map_width, self.map_height), np.inf)
		came_from = np.full((self.map_width, self.map_height, 2), -1, dtype=int)
		visited = np.zeros((self.map_width, self.map_height), dtype=bool)

		start = (self.start_state_map.map_i, self.start_state_map.map_j)
		goal = (self.goal_state_map.map_i, self.goal_state_map.map_j)

		# Create open queue with only the start point
		h = math.hypot(goal[0] - start[0], goal[1] - start[1])
		heapq.heappush([], (h, start))
		open_list = [(h, start)]

		# Set the starting distance to 0
		distance_map[start] = 0

		# 4-connected neighbor moves
		neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]

		# A* Algorithm
		while open_list:
			_, current = heapq.heappop(open_list)
			i, j = current

			if visited[i, j]:
				continue
			visited[i, j] = True

			# Goal check
			if (i, j) == goal:
				break

			for di, dj in neighbors:
				ni, nj = i + di, j + dj

				# Skip out-of-bounds
				if ni < 0 or ni >= self.map_width or nj < 0 or nj >= self.map_height:
					continue

				# Skip obstacles
				if hasattr(self.costmap, 'map') and self.costmap.map[ni][nj] > 0:
					continue

				# Calculate cost of each point
				new_cost = distance_map[i, j] + 1

				# If new path is better, record it
				if new_cost < distance_map[ni, nj]:
					distance_map[ni, nj] = new_cost
					came_from[ni, nj] = [i, j]
					h = math.hypot(goal[0] - ni, goal[1] - nj)
					f = new_cost + h
					heapq.heappush(open_list, (f, (ni, nj)))

		# Create A* path - Work backwards from Goal to Start
		path_points = []
		node = goal
		while not (node[0] == -1 and node[1] == -1):
			path_points.append(node)
			parent_i, parent_j = came_from[node]
			node = (parent_i, parent_j)
			if (parent_i, parent_j) == (start[0], start[1]):
				path_points.append(start)
				break

		path_points.reverse()

		# Add A* path points to Path object
		for p in path_points:
			self.path.add_pose(Pose(map_i=p[0], map_j=p[1], theta=0))

		print("A* path planning complete. Path length:", len(path_points))
		
		# --- Original Bresenham demo below (unchanged) ---
		points = bresenham(
			self.start_state_map.map_i,
			self.start_state_map.map_j,
			self.goal_state_map.map_i,
			self.goal_state_map.map_j
		)

		for p in points:
			self.path.add_pose(Pose(map_i=p[0], map_j=p[1], theta=0))  # theta is wrong
			
		self.path.save_path(file_name="Log\\path.csv")
		self._show_path()


# bresenham algorithm for line generation on grid map
# from http://www.roguebasin.com/index.php?title=Bresenham%27s_Line_Algorithm
def bresenham(x1, y1, x2, y2):
    """Bresenham's Line Algorithm
    Produces a list of tuples from start and end
 
    >>> points1 = get_line((0, 0), (3, 4))
    >>> points2 = get_line((3, 4), (0, 0))
    >>> assert(set(points1) == set(points2))
    >>> print points1
    [(0, 0), (1, 1), (1, 2), (2, 3), (3, 4)]
    >>> print points2
    [(3, 4), (2, 3), (1, 2), (1, 1), (0, 0)]
    """
    # Setup initial conditions

    dx = x2 - x1
    dy = y2 - y1
 
    # Determine how steep the line is
    is_steep = abs(dy) > abs(dx)
 
    # Rotate line
    if is_steep:
        x1, y1 = y1, x1
        x2, y2 = y2, x2
 
    # Swap start and end points if necessary and store swap state
    swapped = False
    if x1 > x2:
        x1, x2 = x2, x1
        y1, y2 = y2, y1
        swapped = True
 
    # Recalculate differentials
    dx = x2 - x1
    dy = y2 - y1
 
    # Calculate error
    error = int(dx / 2.0)
    ystep = 1 if y1 < y2 else -1
 
    # Iterate over bounding box generating points between start and end
    y = y1
    points = []
    for x in range(x1, x2 + 1):
        coord = (y, x) if is_steep else (x, y)
        points.append(coord)
        error -= abs(dy)
        if error < 0:
            y += ystep
            error += dx
 
    # Reverse the list if the coordinates were swapped
    if swapped:
        points.reverse()

    # print points
    return points
