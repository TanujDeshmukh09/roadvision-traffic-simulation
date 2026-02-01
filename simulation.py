import random
import time
import threading
import pygame
import sys
import os
import tkinter as tk
from tkinter import filedialog
# ---- YOLO / detection imports ----
try:
    import torch
except Exception:
    torch = None

# Default values of signal timers
defaultGreen = {0:10, 1:10, 2:10, 3:10}
defaultRed = 150
defaultYellow = 5

signals = []
noOfSignals = 4
currentGreen = 0   # Indicates which signal is green currently
nextGreen = (currentGreen+1)%noOfSignals    # Indicates which signal will turn green next
currentYellow = 0   # Indicates whether yellow signal is on or off 

speeds = {'car':2.25, 'bus':1.8, 'truck':1.8, 'bike':2.5}  # average speeds of vehicles

# Coordinates of vehicles' start
x = {'right':[0,0,0], 'down':[755,727,697], 'left':[1400,1400,1400], 'up':[602,627,657]}    
y = {'right':[348,370,398], 'down':[0,0,0], 'left':[498,466,436], 'up':[800,800,800]}

vehicles = {'right': {0:[], 1:[], 2:[], 'crossed':0}, 'down': {0:[], 1:[], 2:[], 'crossed':0}, 'left': {0:[], 1:[], 2:[], 'crossed':0}, 'up': {0:[], 1:[], 2:[], 'crossed':0}}
vehicleTypes = {0:'car', 1:'bus', 2:'truck', 3:'bike'}
directionNumbers = {0:'right', 1:'down', 2:'left', 3:'up'}

# ---- spawn queues filled by detector; only queued vehicles will spawn ----
spawn_queues = {'right': [], 'down': [], 'left': [], 'up': []}

# Path to your YOLO model (put model.pt in project root or change)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pt")
yolo_model = None

def load_yolo_model(path=MODEL_PATH):
    global yolo_model
    if torch is None:
        print("Torch not available; YOLO disabled.")
        return
    if not os.path.isfile(path):
        print(f"YOLO model not found at {path}; place your model as model.pt")
        return
    try:
        # try ultralytics YOLO first
        try:
            from ultralytics import YOLO as UYOLO
            yolo_model = UYOLO(path)
        except Exception:
            # fallback to torch hub (yolov5)
            yolo_model = torch.hub.load('ultralytics/yolov5', 'custom', path)
        print("YOLO model loaded.")
    except Exception as e:
        print("Failed to load YOLO model:", e)
        yolo_model = None

def detect_and_enqueue(image_path, direction):
    """
    Run detector on image_path, map detected classes to simulation vehicle classes,
    enqueue detected vehicles into spawn_queues[direction].
    Handles multiple YOLO result formats (ultralytics Results, torch.hub yolov5).
    """
    if yolo_model is None:
        print("YOLO model not loaded; skipping detection.")
        return
    try:
        results = yolo_model(image_path)

        # Try to extract class names from different result types
        names = []

        # Case A: ultralytics Results (has .boxes and per-image Results)
        try:
            res0 = results[0] if (isinstance(results, (list, tuple)) and len(results) > 0) else results
            if hasattr(res0, "boxes"):
                # boxes.cls may be tensor or list
                cls_vals = []
                try:
                    cls_vals = res0.boxes.cls.cpu().numpy().tolist()
                except Exception:
                    try:
                        cls_vals = res0.boxes.cls.tolist()
                    except Exception:
                        cls_vals = []
                # names mapping may be on res0 or results
                names_map = getattr(res0, "names", None) or getattr(results, "names", None)
                if names_map and cls_vals:
                    names = [names_map[int(c)] for c in cls_vals]
                elif cls_vals:
                    names = [str(int(c)) for c in cls_vals]
        except Exception:
            pass

        # Case B: yolov5 / torch.hub Results (has .pandas())
        if not names:
            try:
                df = results.pandas().xyxy[0]
                if "name" in df.columns:
                    names = df["name"].tolist()
            except Exception:
                pass

        # If still empty, try a last-resort conversion (some hub models return list of dicts)
        if not names:
            try:
                # try iterating results if it's a list-like with .boxes
                if isinstance(results, (list, tuple)) and len(results) > 0:
                    cand = results[0]
                    if hasattr(cand, "boxes") and hasattr(cand, "cls"):
                        cls_vals = []
                        try:
                            cls_vals = cand.boxes.cls.cpu().numpy().tolist()
                        except Exception:
                            try:
                                cls_vals = cand.boxes.cls.tolist()
                            except Exception:
                                cls_vals = []
                        names_map = getattr(cand, "names", None)
                        if names_map and cls_vals:
                            names = [names_map[int(c)] for c in cls_vals]
                # else leave names empty
            except Exception:
                pass

        if not names:
            print("No detections parsed (unknown result format).")
            return

        # map detector class names to simulation types
        vehicle_class_map = {
            'car': 'car',
            'truck': 'truck',
            'bus': 'bus',
            'motorbike': 'bike', 'motorcycle': 'bike', 'bike': 'bike',
            'bicycle': 'bike',
            'ambulance': 'car',  # map ambulance to car (adjust if needed)
        }
        counts = {}
        for n in names:
            key = str(n).lower()
            vclass = vehicle_class_map.get(key, 'car')  # default to car
            counts[vclass] = counts.get(vclass, 0) + 1

        # enqueue detections for the given direction
        for vclass, cnt in counts.items():
            for _ in range(cnt):
                spawn_queues[direction].append(vclass)
        print(f"Detected for {direction}: {counts}. Enqueued {sum(counts.values())} vehicles.")
    except Exception as e:
        print("Detection failed:", e)

# load model async to avoid blocking UI start
threading.Thread(target=load_yolo_model, daemon=True).start()

# Coordinates of signal image, timer, and vehicle count
signalCoods = [(530,230),(810,230),(810,570),(530,570)]
signalTimerCoods = [(530,210),(810,210),(810,550),(530,550)]

# Coordinates of stop lines
stopLines = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
defaultStop = {'right': 580, 'down': 320, 'left': 810, 'up': 545}
# stops = {'right': [580,580,580], 'down': [320,320,320], 'left': [810,810,810], 'up': [545,545,545]}

# Gap between vehicles
stoppingGap = 15    # stopping gap
movingGap = 15   # moving gap

pygame.init()
simulation = pygame.sprite.Group()

class TrafficSignal:
    def __init__(self, red, yellow, green):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.signalText = ""
        
class Vehicle(pygame.sprite.Sprite):
    def __init__(self, lane, vehicleClass, direction_number, direction):
        pygame.sprite.Sprite.__init__(self)
        self.lane = lane
        self.vehicleClass = vehicleClass
        self.speed = speeds[vehicleClass]
        self.direction_number = direction_number
        self.direction = direction
        self.x = x[direction][lane]
        self.y = y[direction][lane]
        self.crossed = 0
        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1
        path = "images/" + direction + "/" + vehicleClass + ".png"
        self.image = pygame.image.load(path)

        if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):    # if more than 1 vehicle in the lane of vehicle before it has crossed stop line
            if(direction=='right'):
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].image.get_rect().width - stoppingGap         # setting stop coordinate as: stop coordinate of next vehicle - width of next vehicle - gap
            elif(direction=='left'):
                self.stop = vehicles[direction][lane][self.index-1].stop + vehicles[direction][lane][self.index-1].image.get_rect().width + stoppingGap
            elif(direction=='down'):
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].image.get_rect().height - stoppingGap
            elif(direction=='up'):
                self.stop = vehicles[direction][lane][self.index-1].stop + vehicles[direction][lane][self.index-1].image.get_rect().height + stoppingGap
        else:
            self.stop = defaultStop[direction]
            
        # Set new starting and stopping coordinate
        if(direction=='right'):
            temp = self.image.get_rect().width + stoppingGap    
            x[direction][lane] -= temp
        elif(direction=='left'):
            temp = self.image.get_rect().width + stoppingGap
            x[direction][lane] += temp
        elif(direction=='down'):
            temp = self.image.get_rect().height + stoppingGap
            y[direction][lane] -= temp
        elif(direction=='up'):
            temp = self.image.get_rect().height + stoppingGap
            y[direction][lane] += temp
        simulation.add(self)

    def render(self, screen):
        screen.blit(self.image, (self.x, self.y))

    def move(self):
        if(self.direction=='right'):
            if(self.crossed==0 and self.x+self.image.get_rect().width>stopLines[self.direction]):   # if the image has crossed stop line now
                self.crossed = 1
            if((self.x+self.image.get_rect().width<=self.stop or self.crossed == 1 or (currentGreen==0 and currentYellow==0)) and (self.index==0 or self.x+self.image.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - movingGap))):                
            # (if the image has not reached its stop coordinate or has crossed stop line or has green signal) and (it is either the first vehicle in that lane or it is has enough gap to the next vehicle in that lane)
                self.x += self.speed  # move the vehicle
        elif(self.direction=='down'):
            if(self.crossed==0 and self.y+self.image.get_rect().height>stopLines[self.direction]):
                self.crossed = 1
            if((self.y+self.image.get_rect().height<=self.stop or self.crossed == 1 or (currentGreen==1 and currentYellow==0)) and (self.index==0 or self.y+self.image.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - movingGap))):                
                self.y += self.speed
        elif(self.direction=='left'):
            if(self.crossed==0 and self.x<stopLines[self.direction]):
                self.crossed = 1
            if((self.x>=self.stop or self.crossed == 1 or (currentGreen==2 and currentYellow==0)) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].image.get_rect().width + movingGap))):                
                self.x -= self.speed   
        elif(self.direction=='up'):
            if(self.crossed==0 and self.y<stopLines[self.direction]):
                self.crossed = 1
            if((self.y>=self.stop or self.crossed == 1 or (currentGreen==3 and currentYellow==0)) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].image.get_rect().height + movingGap))):                
                self.y -= self.speed

# Initialization of signals with default values
def initialize():
    ts1 = TrafficSignal(0, defaultYellow, defaultGreen[0])
    signals.append(ts1)
    ts2 = TrafficSignal(ts1.red+ts1.yellow+ts1.green, defaultYellow, defaultGreen[1])
    signals.append(ts2)
    ts3 = TrafficSignal(defaultRed, defaultYellow, defaultGreen[2])
    signals.append(ts3)
    ts4 = TrafficSignal(defaultRed, defaultYellow, defaultGreen[3])
    signals.append(ts4)
    repeat()

def repeat():
    global currentGreen, currentYellow, nextGreen
    while(signals[currentGreen].green>0):   # while the timer of current green signal is not zero
        updateValues()
        time.sleep(1)
    currentYellow = 1   # set yellow signal on
    # reset stop coordinates of lanes and vehicles 
    for i in range(0,3):
        for vehicle in vehicles[directionNumbers[currentGreen]][i]:
            vehicle.stop = defaultStop[directionNumbers[currentGreen]]
    while(signals[currentGreen].yellow>0):  # while the timer of current yellow signal is not zero
        updateValues()
        time.sleep(1)
    currentYellow = 0   # set yellow signal off
    
     # reset all signal times of current signal to default times
    signals[currentGreen].green = defaultGreen[currentGreen]
    signals[currentGreen].yellow = defaultYellow
    signals[currentGreen].red = defaultRed
       
    currentGreen = nextGreen # set next signal as green signal
    nextGreen = (currentGreen+1)%noOfSignals    # set next green signal
    signals[nextGreen].red = signals[currentGreen].yellow+signals[currentGreen].green    # set the red time of next to next signal as (yellow time + green time) of next signal
    repeat()  

# Update values of the signal timers after every second
def updateValues():
    for i in range(0, noOfSignals):
        if(i==currentGreen):
            if(currentYellow==0):
                signals[i].green-=1
            else:
                signals[i].yellow-=1
        else:
            signals[i].red-=1

# Generating vehicles in the simulation
def generateVehicles():
    """
    Spawn vehicles only from spawn_queues populated by detect_and_enqueue.
    If no images / no detections -> no vehicles spawn.
    """
    while True:
        spawned = False
        # iterate directions and spawn one vehicle per iteration if available
        for direction in ['right', 'down', 'left', 'up']:
            if spawn_queues[direction]:
                vclass = spawn_queues[direction].pop(0)
                lane_number = random.randint(0,2)   # choose lane (0..2)
                Vehicle(lane_number, vclass, list(directionNumbers.keys())[list(directionNumbers.values()).index(direction)], direction)
                spawned = True
                # small pause between spawns to spread them out visually
                time.sleep(0.5)
        if not spawned:
            # nothing to spawn, sleep longer and retry
            time.sleep(0.5)

def pick_image_file():
    # Open a native file dialog to choose an image
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askopenfilename(
        title="Choose an image",
        filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.gif"), ("All files", "*.*")]
    )
    root.destroy()
    return path

def load_scaled_image(path, max_size):
    try:
        img = pygame.image.load(path).convert_alpha()
        w, h = img.get_size()
        max_w, max_h = max_size
        scale = min(max_w / w, max_h / h)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return pygame.transform.smoothscale(img, new_size)
    except Exception as e:
        print(f"Failed to load image: {e}")
        return None

class Main:
    thread1 = threading.Thread(name="initialization",target=initialize, args=())    # initialization
    thread1.daemon = True
    thread1.start()

    # Colours 
    black = (0, 0, 0)
    white = (255, 255, 255)

    # Screensize 
    screenWidth = 1400
    screenHeight = 800
    screenSize = (screenWidth, screenHeight)

    # Setting background image i.e. image of intersection
    background = pygame.image.load('images/intersection.png')

    screen = pygame.display.set_mode(screenSize)
    pygame.display.set_caption("SIMULATION")

    # Loading signal images and font
    redSignal = pygame.image.load('images/signals/red.png')
    yellowSignal = pygame.image.load('images/signals/yellow.png')
    greenSignal = pygame.image.load('images/signals/green.png')
    font = pygame.font.Font(None, 30)

    # ---- Upload Image Holders (UI state) ----
    holder_size = (220, 130)
    holder_bg = (30, 40, 30, 200)       # semi-transparent background (RGBA)
    holder_border = (200, 200, 200)
    # Place holders off the road into green spaces (top, right, bottom, left)
    holders = {
        'up':    {'rect': pygame.Rect((806, 26),   holder_size), 'key': pygame.K_u, 'label': 'Top',    'surf': None, 'spawn': 'down'},
        'right': {'rect': pygame.Rect((1140, 200),holder_size), 'key': pygame.K_r, 'label': 'Right',  'surf': None, 'spawn': 'left'},
        'down':  {'rect': pygame.Rect((806, 626), holder_size), 'key': pygame.K_d, 'label': 'Bottom', 'surf': None, 'spawn': 'up'},
        'left':  {'rect': pygame.Rect((20, 200),  holder_size), 'key': pygame.K_l, 'label': 'Left',   'surf': None, 'spawn': 'right'},
    }
    # ----------------------------------------

    thread2 = threading.Thread(name="generateVehicles",target=generateVehicles, args=())    # Generating vehicles
    thread2.daemon = True
    thread2.start()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit()
            # Press U/R/D/L to upload to that side
            elif event.type == pygame.KEYDOWN:
                for key, h in holders.items():
                    if event.key == h['key']:
                        selected = pick_image_file()
                        if selected:
                            h['surf'] = load_scaled_image(selected, holder_size)
                            spawn_dir = h.get('spawn', key)
                            threading.Thread(target=detect_and_enqueue, args=(selected, spawn_dir), daemon=True).start()
                        break
            # Click any holder to upload
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for key, h in holders.items():
                    if h['rect'].collidepoint(event.pos):
                        selected = pick_image_file()
                        if selected:
                            h['surf'] = load_scaled_image(selected, holder_size)
                            spawn_dir = h.get('spawn', key)
                            threading.Thread(target=detect_and_enqueue, args=(selected, spawn_dir), daemon=True).start()
                        break

        screen.blit(background,(0,0))   # display background in simulation
        for i in range(0,noOfSignals):  # display signal and set timer according to current status: green, yello, or red
            if(i==currentGreen):
                if(currentYellow==1):
                    signals[i].signalText = signals[i].yellow
                    screen.blit(yellowSignal, signalCoods[i])
                else:
                    signals[i].signalText = signals[i].green
                    screen.blit(greenSignal, signalCoods[i])
            else:
                if(signals[i].red<=10):
                    signals[i].signalText = signals[i].red
                else:
                    signals[i].signalText = "---"
                screen.blit(redSignal, signalCoods[i])
        signalTexts = ["","","",""]

        # display signal timer
        for i in range(0,noOfSignals):  
            signalTexts[i] = font.render(str(signals[i].signalText), True, white, black)
            screen.blit(signalTexts[i],signalTimerCoods[i])

        # display the vehicles
        for vehicle in simulation:  
            screen.blit(vehicle.image, [vehicle.x, vehicle.y])
            vehicle.move()

        # ---- Draw Upload Image Holders (improved look) ----
        for key, h in holders.items():
            # semi-transparent bg
            s = pygame.Surface(h['rect'].size, pygame.SRCALPHA)
            s.fill(holder_bg)
            screen.blit(s, h['rect'].topleft)
            # rounded border for nicer look (pygame 2.x supports border_radius)
            try:
                pygame.draw.rect(screen, holder_border, h['rect'], 2, border_radius=8)
            except TypeError:
                pygame.draw.rect(screen, holder_border, h['rect'], 2)

            if h['surf']:
                img_rect = h['surf'].get_rect()
                img_rect.center = h['rect'].center
                screen.blit(h['surf'], img_rect.topleft)
            else:
                key_name = pygame.key.name(h['key']).upper()
                line1 = font.render(f"{h['label']} (Press {key_name})", True, (230,230,230))
                line2 = font.render("Click to upload image", True, (200,200,200))
                screen.blit(line1, (h['rect'].x + 10, h['rect'].y + 12))
                screen.blit(line2, (h['rect'].x + 10, h['rect'].y + 44))

            # show queued vehicle count for the spawn direction
            spawn_dir = h.get('spawn', key)
            qcount = len(spawn_queues.get(spawn_dir, []))
            qc_text = font.render(f"Queued: {qcount}", True, (255,220,120))
            screen.blit(qc_text, (h['rect'].right - qc_text.get_width() - 8, h['rect'].y + 10))
        # ----------------------------------

        pygame.display.update()


Main()