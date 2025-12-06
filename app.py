from flask import Flask, request, send_file, render_template_string
import cv2
import numpy as np
import imutils
import tempfile

app = Flask(__name__)

@app.route("/")
def home():
    html = open("index.html").read()
    return render_template_string(html)

@app.route("/process", methods=["POST"])
def process():
    file = request.files["image"]
    operation = request.form["operation"]

    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

    # Section 1
    if operation == "gray":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    elif operation == "binary":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    elif operation == "rgb":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    elif operation == "hsv":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Section 2
    elif operation == "resize":
        img = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)

    elif operation == "crop":
        h, w = img.shape[:2]
        img = img[h//4:3*h//4, w//4:3*w//4]

    elif operation == "flip_h":
        img = cv2.flip(img, 1)

    elif operation == "flip_v":
        img = cv2.flip(img, 0)

    elif operation == "rotate":
        img = imutils.rotate(img, 45)

    elif operation == "rotate_b":
        img = imutils.rotate_bound(img, 45)

    # Section 3
    elif operation == "gaussian":
        img = cv2.GaussianBlur(img, (7,7), 0)

    elif operation == "median":
        img = cv2.medianBlur(img, 5)

    elif operation == "mean":
        img = cv2.blur(img, (5,5))

    # Section 4 – HIGH PASS / LOW PASS
    elif operation == "sharpen":
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        img = cv2.filter2D(img, -1, kernel)

    elif operation == "canny":
        img = cv2.Canny(img, 100, 200)

    elif operation == "sobelx":
        img = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)

    elif operation == "sobely":
        img = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    elif operation == "laplacian":
        img = cv2.Laplacian(img, cv2.CV_64F)

    # Section 5
    elif operation == "equalize":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.equalizeHist(gray)

    elif operation == "split":
        b,g,r = cv2.split(img)
        img = r

    elif operation == "merge":
        b,g,r = cv2.split(img)
        img = cv2.merge([r,g,b])

    # Return processed image
    temp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(temp.name, img)
    return send_file(temp.name, mimetype="image/jpeg")


app.run(debug=True)
