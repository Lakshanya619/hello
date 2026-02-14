from huggingface_hub import InferenceClient
from PIL import Image, ImageEnhance, ImageFilter
from config import HF_API_KEY

# Create client
client = InferenceClient(token=HF_API_KEY)

MODEL = "runwayml/stable-diffusion-v1-5"



def generate_image_from_text(prompt):
    image = client.text_to_image(
        prompt,
        model=MODEL,   
        guidance_scale=7.5,
        num_inference_steps=30
    )
    return image.convert("RGB")


def post_process_image(image):
    image = ImageEnhance.Brightness(image).enhance(1.2)
    image = ImageEnhance.Contrast(image).enhance(1.3)
    image = image.filter(ImageFilter.GaussianBlur(radius=2))
    return image


def main():
    print("🎨 AI Image Generator (Fixed Version)")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("Enter image description:\n")

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        try:
            print("Generating image...")
            image = generate_image_from_text(user_input)

            print("Applying post-processing...")
            processed_image = post_process_image(image)

            processed_image.show()

            save_option = input("Save image? (yes/no): ").strip().lower()
            if save_option == "yes":
                file_name = input("Enter filename (without extension): ").strip()
                processed_image.save(f"{file_name}.png")
                print(f"Saved as {file_name}.png")

            print("-" * 60)

        except Exception as e:
             import traceback
    traceback.print_exc()
    print("-" * 60)


   


if __name__ == "__main__":
    main()
