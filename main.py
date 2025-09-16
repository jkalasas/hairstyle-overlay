import asyncio
import json
import argparse
import os
from dotenv import load_dotenv
from pathlib import Path

from gemini_webapi import GeminiClient
from gemini_webapi.constants import Model

# Load environment variables from a .env file if present
load_dotenv()

Secure_1PSID = os.getenv("SECURE_1PSID")
Secure_1PSIDTS = os.getenv("SECURE_1PSIDTS")

BEST_HAIRSTYLE = """
You are an expert in hairstyles. Determine the face shape of the person in the image and suggest the best hairstyle that complements their features.

Respond in JSON format with the following structure:
{
    "face_shape": "<determined face shape>",
    "best_hairstyle": "<suggested hairstyle>"
}
"""


def remove_codeblock(text: str, format=None) -> str:
    result = text
    if text.startswith(f"```{format}"):
        result = text.removeprefix(f"```{format}")
    else:
        result = text.removeprefix("```")
    return result.removesuffix("```")


async def best_hairstyle(client: GeminiClient, image_path: str):
    response = await client.generate_content(
        BEST_HAIRSTYLE,
        files=[image_path],
        model=Model.G_2_5_FLASH,
    )

    return json.loads(remove_codeblock(response.text, "json"))


async def overlay_hairstyle(client: GeminiClient, image_path: str, hairstyle: str):
    prompt = f"Edit the person's hair to {hairstyle}"
    response = await client.generate_content(
        prompt,
        files=[image_path],
        model=Model.G_2_5_FLASH,
    )

    return response.images


async def main(target_image: str, output_dir: str, sid: str | None, sidts: str | None):
    sid = sid or Secure_1PSID
    sidts = sidts or Secure_1PSIDTS

    if not sid or not sidts:
        raise RuntimeError(
            "Missing credentials: provide --sid/--sidts or set SECURE_1PSID and SECURE_1PSIDTS env vars."
        )

    client = GeminiClient(sid, sidts)
    await client.init(
        timeout=120, auto_close=False, close_delay=300, auto_refresh=True, verbose=False
    )

    hairstyle_data = await best_hairstyle(client, target_image)

    print("Best hairstyle suggestion: ", hairstyle_data)

    edited_images = await overlay_hairstyle(
        client, target_image, hairstyle_data["best_hairstyle"]
    )
    # Ensure output directory exists
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for i, image in enumerate(edited_images):
        await image.save(path=str(out_path), filename=f"hairstyle_{i}.png")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Suggest and overlay best hairstyle using Gemini"
    )
    parser.add_argument(
        dest="target_image",
        help="Path to the target image file",
    )
    parser.add_argument(
        "--output",
        "-o",
        dest="output_dir",
        default="output",
        help="Directory to save edited images",
    )
    parser.add_argument(
        "--sid",
        dest="sid",
        default=None,
        help="Gemini Secure_1PSID. Defaults to $SECURE_1PSID if unset.",
    )
    parser.add_argument(
        "--sidts",
        dest="sidts",
        default=None,
        help="Gemini Secure_1PSIDTS. Defaults to $SECURE_1PSIDTS if unset.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(args.target_image, args.output_dir, args.sid, args.sidts))
