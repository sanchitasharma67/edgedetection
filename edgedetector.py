import cv2
import numpy as np
import matplotlib.pyplot as plt

def display_image( title,image='Image'):
    plt.figure(figsize=(10, 10))
    if len(image.shape) == 2:
        plt.imshow(image, cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  
    plt.title(title)
    plt.axis('off')
    plt.show() 


def  interactive_edge_detection(imagepath):
    image = cv2.imread(imagepath)
    if image is None:
        print("Error: Could not load image.")
        return None
    GRimage = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    display_image('Original Image', image)
    display_image('Grayscale Image', GRimage)

    print("select any options.")
    print("1. sobel edge detection")
    print("2. canny edge detection")
    print("3. laplacian edge detection")
    print("4.Gaussian Smoothing")
    print("5.Median Filtering")
    print("6. Exit")

    while True:
        choice = input("Enter your choice (1-6): ")
        if choice == '1':
            sobelx = cv2.Sobel(GRimage, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(GRimage, cv2.CV_64F, 0, 1, ksize=5)
            sobel_combined = cv2.magnitude(sobelx, sobely)
            display_image('Sobel Edge Detection', sobel_combined)
        elif choice == '2':
            edges = cv2.Canny(GRimage, 100, 200)
            display_image('Canny Edge Detection', edges)
        elif choice == '3':
            laplacian = cv2.Laplacian(GRimage, cv2.CV_64F)
            display_image('Laplacian Edge Detection', np.abs(laplacian).astype(np.uint8))
        elif choice == '4':
            gaussian_blur = cv2.GaussianBlur(image, (5, 5), 0)
            display_image('Gaussian Smoothing', gaussian_blur)
        elif choice == '5':
            median_blur = cv2.medianBlur(image, 5)
            display_image('Median Filtering', median_blur)
        elif choice == '6':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")

interactive_edge_detection('example.jpg')  # Replace with your image path
        