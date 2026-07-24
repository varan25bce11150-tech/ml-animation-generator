import requests

url = "http://localhost:8000/animate"
image_path = "test_image.jpg"  # Path to a test image

with open(image_path, "rb") as img_file:
    files = {"file": ("test_image.jpg", img_file, "image/jpeg")}
    response = requests.post(url, files=files)

if response.status_code == 200:
    with open("output_animation.mp4", "wb") as out_file:
        out_file.write(response.content)
    print("Success! Saved generated video to output_animation.mp4")
else:
    print(f"Error {response.status_code}: {response.text}")
