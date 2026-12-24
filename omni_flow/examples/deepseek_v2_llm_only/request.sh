SESSION_ID="multi-round-$(date +%s)"

ROUND0_MESSAGE="In the year 2150, climate disasters had reshaped the world. Most paper books were gone—destroyed by floods, fires, or simply abandoned as digital screens took over. But in the ruins of an old city, a hidden building remained: The Central Archive, the last free public library. Its guardian, 70-year-old Professor Elias, refused to let knowledge die. “"

ROUND1_MESSAGE="Every morning, Elias woke before sunrise to repair crumbling books with acid-free tape and digitize them using a solar-powered scanner. His only helper was Mira, a 16-year-old girl who had lost her parents in the Great Migration. She believed books held souls that screens couldn't replicate. One day, a group of Tech Enforcers arrived. This place is obsolete, their leader declared. All information belongs in the Global Cloud now. Elias argued, The Cloud can be hacked, censored, or lost. Paper endures. The leader sneered, Then endure this. They began seizing books to be recycled. Mira rushed to the basement, where Elias had secretly stored rare volumes. She found a handwritten journal from 2024 describing how to grow crops in polluted soil—a skill now vital. That night, Mira and Elias hatched a plan. They distributed books to local children, who hid them in backpacks. Meanwhile, Elias hacked into the Enforcers' database, exposing their plan to erase historical records. The public outcry forced the Enforcers to retreat. Weeks later, the library became a community hub. Scientists used old journals to revive extinct plants, and elders recorded oral histories. Elias smiled as children debated stories from 20th-century novels. Knowledge isn't just data, he told Mira. It's freedom. What does obsolete mean in the context of the Enforcers' argument?"

ROUND01_MESSAGE=$ROUND0_MESSAGE$ROUND1_MESSAGE
echo $ROUND01_MESSAGE

FULL_MESSAGE=$ROUND01_MESSAGE$ROUND01_MESSAGE$ROUND01_MESSAGE

python3 omni_flow/examples/tools/openai_chat_client.py \
  --url http://127.0.0.1:8181/v1/chat/completions <<EOF
{
  "name": "send_request",
  "meta": {
    "session_id": "$SESSION_ID"
  },
  "input_params": {
    "input_request": {
        "messages": [
            {"role": "user", "content": "$ROUND01_MESSAGE"}
        ],
        "raw_text": true,
        "sampling_params": {
            "max_new_tokens": 512,
            "temperature": 0,
            "top_k": 1,
            "ignore_eos": true
        }
    }
  }
}
EOF
