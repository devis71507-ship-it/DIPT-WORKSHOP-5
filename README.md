## DIPT-WORKSHOP-5
## License Plate Detection using OpenCV and Haar Cascade Classifier
## Name : DEVI S
## Reg.no : 212225100008
## Aim
To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, draw bounding boxes, crop the detected region, and blur the license plate to improve privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

## Software Used
Python 3.7 or above  
OpenCV (opencv-python)  
NumPy  
Matplotlib  
Jupyter Notebook (Anaconda)  
Haar Cascade File: haarcascade_russian_plate_number.xml

## Algorithm
Import necessary libraries such as OpenCV and Matplotlib  
Read the input vehicle image  
Convert the original image to grayscale for faster computation  
Load the Haar Cascade classifier for license plate detection  
Detect license plate using detectMultiScale function  
Draw rectangle around detected area  
Crop the detected region using numpy slicing with (x, y, w, h) values  
Apply median blurring on the cropped region  
Replace the original region with blurred version  
Display final result using Matplotlib

## Program

```
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
img = cv2.imread('car_plate.jpg')

if img is None:
    print("Image not loaded")
else:
    print("Image loaded successfully")
# Function to display image properly in matplotlib

def display(img):
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(12,8))
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.show()
cascade_path = 'haarcascade_licence_plate_rus_16stages.xml'

plate_cascade = cv2.CascadeClassifier(cascade_path)

if plate_cascade.empty():
    print("Error loading cascade classifier")
    print("Current Working Directory:")
    print(os.getcwd())
else:
    print("Cascade classifier loaded successfully!")

def detect_plate(img):
    
    plate_img = img.copy()
    
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    
    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )
    
    for (x, y, w, h) in plates:
        
        cv2.rectangle(
            plate_img,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            3
        )
    
    return plate_img

def blur_plate(img):
    
    plate_img = img.copy()
    
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    
    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )
    
    for (x, y, w, h) in plates:
        
        # Region of Interest (ROI)
        roi = plate_img[y:y+h, x:x+w]
        
        # Blur the ROI
        blurred_roi = cv2.medianBlur(roi, 35)
        
        # Replace original ROI with blurred ROI
        plate_img[y:y+h, x:x+w] = blurred_roi
    
    return plate_img
```

## Output

<img width="735" height="655" alt="image" src="https://github.com/user-attachments/assets/870acf0e-c442-47c3-bfb2-718f5d0c93e0" />

<img width="706" height="627" alt="image" src="https://github.com/user-attachments/assets/af5dac23-3772-47a0-976d-86eeb7ba2880" />

## Modification Done

Parameter tuning was performed by adjusting scaleFactor and minNeighbors values in detectMultiScale to improve accuracy and reduce false detections. Median blur was applied to protect license plate information.

## Result

The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.

## Conclusion

This workshop demonstrates how classical computer vision methods like Haar Cascades can be used for real-time applications such as automated toll systems, smart parking, and traffic surveillance. Proper preprocessing and parameter tuning significantly improve detection results.
