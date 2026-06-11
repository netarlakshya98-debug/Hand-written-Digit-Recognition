import pygame, sys
from pygame.locals import *
import numpy as np
import tensorflow as tf
import cv2

# Window dimensions
WINDOWSIZEX = 640
WINDOWSIZEY = 480

BOUNDRYINC = 5

# Colors (R, G, B)
white = (255, 255, 255)
black = (0, 0, 0)
red = (255, 0, 0)

IMAGESAVE = False
PREDICT = True  

# Load your trained model
MODEL = tf.keras.models.load_model('best_model.keras')

LABELS = {0:"zero", 1:"one", 2:"two", 3:"three", 4:"four", 5:"five", 6:"six", 7:"seven", 8:"eight", 9:"nine"}

# Initialize Pygame
pygame.init()

font = pygame.font.Font('freesansbold.ttf', 18)
DISPLAYSURF = pygame.display.set_mode((WINDOWSIZEX, WINDOWSIZEY))
pygame.display.set_caption('Digit board')

iswriting = False

# Coordinate lists for tracking stroke bounds
NUMBER_X_COR = []
NUMBER_Y_COR = []

imag_cnt = 1

# Main Loop
while True:
    for event in pygame.event.get():
        if event.type == QUIT:
            pygame.quit()
            sys.exit()
            
        if event.type == MOUSEMOTION and iswriting:
            xcord, ycord = event.pos
            pygame.draw.circle(DISPLAYSURF, white, (xcord, ycord), 4, 0)
            NUMBER_X_COR.append(xcord)
            NUMBER_Y_COR.append(ycord)
            
        if event.type == MOUSEBUTTONDOWN:
            iswriting = True
            
        if event.type == MOUSEBUTTONUP:
            iswriting = False
            
            # Process coordinates if the user actually drew something
            if len(NUMBER_X_COR) > 0 and len(NUMBER_Y_COR) > 0:
                NUMBER_X_COR = sorted(NUMBER_X_COR)
                NUMBER_Y_COR = sorted(NUMBER_Y_COR)
                
                # Bounding box limits calculations
                rect_min_x = max(NUMBER_X_COR[0] - BOUNDRYINC, 0)
                rect_max_x = min(NUMBER_X_COR[-1] + BOUNDRYINC, WINDOWSIZEX)
                
                rect_min_y = max(NUMBER_Y_COR[0] - BOUNDRYINC, 0)
                rect_max_y = min(NUMBER_Y_COR[-1] + BOUNDRYINC, WINDOWSIZEY)
                
                # Clear tracking lists so they are ready for the next digit stroke
                NUMBER_X_COR = []
                NUMBER_Y_COR = []
                
                # Slice the raw canvas pixel region
                img_arr = np.array(pygame.PixelArray(DISPLAYSURF))[rect_min_x:rect_max_x, rect_min_y:rect_max_y]
                
                if IMAGESAVE:
                    cv2.imwrite("image.png", img_arr.astype(np.uint8))
                    imag_cnt += 1
                    
                if PREDICT:
                    # 1. Convert data type from uint32 to float32
                    img_ready = img_arr.astype(np.float32)
                    
                    # 2. Transpose the matrix to fix Pygame [x,y] vs OpenCV [y,x] orientation mismatch
                    img_ready = np.transpose(img_ready)
                    
                    # 3. Clean and binarize raw pixel color mappings into clear 0s and 255s
                    _, img_binarized = cv2.threshold(img_ready, 0, 255, cv2.THRESH_BINARY)
                    
                    # 4. NOTE: UNCOMMENT THE LINE BELOW if your model expects a white background with black text!
                    # img_binarized = cv2.bitwise_not(img_binarized)

                    # 5. Resize and scale image variables down to normalize values between 0.0 and 1.0
                    img = cv2.resize(img_binarized, (28, 28))
                    img = img / 255.0
                    
                    # 6. Reshape array format to match structural inference shapes (1, 28, 28, 1)
                    img_input = img.reshape(1, 28, 28, 1)
                    
                    # Execute classification prediction via model
                    predictions = MODEL.predict(img_input)
                    label = str(LABELS[np.argmax(predictions)])
                    
                    # Generate text layers on top of the Pygame UI
                    textsurface = font.render(label, True, red)
                    text_rect = textsurface.get_rect()
                    
                    # Place label dynamically next to bounding box location
                    text_rect.left = rect_min_x
                    text_rect.bottom = rect_max_y
                    
                    DISPLAYSURF.blit(textsurface, text_rect)
                    
        if event.type == KEYDOWN:
            if event.unicode == "n":
                DISPLAYSURF.fill(black)
                
    # Update display window every frame refresh tick
    pygame.display.update()