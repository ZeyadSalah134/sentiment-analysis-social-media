"""
Dataset Generator for Social Media Sentiment Analysis
Generates a realistic synthetic dataset of social media posts
"""

import pandas as pd
import numpy as np
import random
import csv

random.seed(42)
np.random.seed(42)

# --- Positive post templates ---
positive_posts = [
    "Just had the most amazing coffee at my favorite café! ☕ Absolutely love starting my day like this! #MorningVibes",
    "So grateful for such wonderful friends who always show up when you need them most 💕 #Blessed",
    "Finally got the promotion I've been working towards for months! Hard work really does pay off! 🎉",
    "This product completely changed my life! Best purchase I've ever made. Highly recommend to everyone!",
    "Beautiful sunset today 🌅 Moments like these remind me how incredible life can be. #Grateful",
    "Just finished my first 5K run! Never thought I could do it but here we are! 💪 #FitnessGoals",
    "Loving every second of this vacation. The views here are absolutely breathtaking! 😍 #Travel",
    "The customer service at this store was outstanding. They went above and beyond to help me!",
    "Had the best birthday ever thanks to my amazing family. Feeling so loved and appreciated! 🎂",
    "This new restaurant in town is a MUST try. The food is divine and the atmosphere is perfect!",
    "Just adopted the cutest puppy! My heart is so full right now 🐶 #AdoptDontShop",
    "Incredible concert last night! The energy was electric and the performance was flawless! 🎵",
    "So excited to announce that I got accepted into my dream university! Dreams really do come true!",
    "This app is fantastic! Exactly what I needed. The interface is smooth and intuitive. 5 stars! ⭐",
    "What a beautiful morning for a walk in the park. Nature always knows how to lift your spirits 🌿",
    "Just got my exam results back - passed with distinction! All that studying was totally worth it!",
    "The new update to this software is absolutely amazing. So many improvements! Well done team!",
    "Feeling so inspired after attending that workshop today. Learned so much and met amazing people!",
    "My order arrived early and everything was perfectly packaged. This company never disappoints! 📦",
    "Just had a brilliant team meeting where we came up with some incredible ideas! Love my work! 🚀",
    "This book is a masterpiece. Could not put it down all weekend! Highly recommend to everyone!",
    "So proud of my little one for winning the school spelling bee! Brilliant effort! 🏆",
    "The new season of this show is absolutely incredible. Every episode leaves me wanting more!",
    "Just finished redecorating my room and I am obsessed with how it turned out! 🏠 #HomeDecor",
    "Woke up feeling refreshed and motivated. Today is going to be a great day! ✨ #GoodVibes",
]

# --- Negative post templates ---
negative_posts = [
    "Worst customer service I have ever experienced. Waited 2 hours and no one even apologized. Never coming back!",
    "This product broke after just one week. Complete waste of money. Avoid at all costs! 😡",
    "So frustrated with this app. It keeps crashing every time I try to use it. Absolutely useless!",
    "Ordered food 2 hours ago and it still hasn't arrived. Completely unacceptable! Very disappointed.",
    "The quality of this item is terrible. Nothing like what was shown in the photos. Total scam!",
    "Traffic was absolutely awful today. Missed my meeting because of the ridiculous congestion. 😤",
    "My flight got cancelled with zero notice. Now stranded at the airport with no help from the airline.",
    "This restaurant was a massive disappointment. Cold food, rude staff, and overpriced for the quality.",
    "Lost all my work because the software crashed without saving. Months of work gone! Furious! 💢",
    "The noise from the construction next door is unbearable. Can't sleep or focus on anything.",
    "Terrible experience at the hospital today. Waited 5 hours and felt completely ignored by staff.",
    "My internet has been down for 3 days. The provider keeps giving excuses and no solutions. Pathetic!",
    "So disappointed with this movie. The trailer was misleading and the plot made no sense at all.",
    "This diet app is useless. It gives generic advice and the calorie counter is completely inaccurate.",
    "Package arrived completely damaged. The company offered no real solution. Never ordering again!",
    "My gym keeps raising prices but the equipment gets worse every month. Complete rip-off! 😠",
    "Had to deal with a really rude coworker today. No professionalism whatsoever. Very upsetting.",
    "The subscription auto-renewed without any warning and I can't get a refund. Total robbery!",
    "So tired of fake friends who only show up when they need something. Truly exhausting! 😔",
    "Parking was a nightmare. Circled for 45 minutes and still had to walk miles. Awful experience.",
    "The delivery driver left my package in the rain and everything is ruined. Completely unacceptable!",
    "This hotel was nothing like the description online. Dirty rooms, broken AC, and horrible service.",
    "My new phone has been nothing but problems since day one. The battery drains in hours. Regret buying.",
    "The update completely broke the app. All my settings are gone and now it runs worse than before!",
    "So stressed out with work lately. Unrealistic deadlines and zero support from management. Burnout is real.",
]

# --- Neutral post templates ---
neutral_posts = [
    "Just read an article about climate change. There are many factors to consider on all sides.",
    "Watched the news today. Lots of things happening around the world as usual.",
    "Tried a new recipe for dinner. It was okay, nothing special but not bad either.",
    "The weather today was average for this time of year. Nothing remarkable.",
    "Attended a work meeting this afternoon. We discussed Q3 targets and updated timelines.",
    "Noticed a new coffee shop opened on Main Street. Might check it out sometime.",
    "Read about the new smartphone release. It has some new features compared to the previous model.",
    "The commute this morning took about 30 minutes as usual. Normal day.",
    "Finished the report I was working on. Submitted it to the manager for review.",
    "The supermarket was out of my usual brand so I got a different one. Should be fine.",
    "Checked the weather forecast for the weekend. It looks like it will be partly cloudy.",
    "Got a haircut today. It looks similar to before, just a trim.",
    "Browsed some articles about machine learning trends. Interesting developments in the field.",
    "The bus was 5 minutes late today. Arrived at the station just in time regardless.",
    "Had a routine check-up at the doctor. Everything seems to be within normal ranges.",
    "Updated my phone software today. The changelog mentioned some bug fixes and improvements.",
    "Looking at apartments in a new city. There are various options at different price ranges.",
    "Went to the library and returned my books. Picked up a couple of new ones on history.",
    "The quarterly report was released today. Revenue was in line with analyst expectations.",
    "Watched a documentary about ocean life. It covered various species and their habitats.",
    "The meeting ran a bit long today. We went over the project milestones and discussed next steps.",
    "Received my monthly bank statement. Expenses and income are about what I expected.",
    "Checked in at the hotel. The room is standard sized, clean, and has the usual amenities.",
    "Downloaded a new productivity app. Will test it out over the next few days.",
    "The article discussed pros and cons of remote work. Different companies have different approaches.",
]

# Build dataset
all_posts = []

for post in positive_posts:
    all_posts.append({
        "id": len(all_posts) + 1,
        "text": post,
        "platform": random.choice(["Twitter", "Instagram", "Facebook", "Reddit", "LinkedIn"]),
        "likes": random.randint(50, 2000),
        "shares": random.randint(5, 500),
        "sentiment": "positive",
        "sentiment_score": round(random.uniform(0.55, 1.0), 2),
    })

for post in negative_posts:
    all_posts.append({
        "id": len(all_posts) + 1,
        "text": post,
        "platform": random.choice(["Twitter", "Instagram", "Facebook", "Reddit", "LinkedIn"]),
        "likes": random.randint(10, 800),
        "shares": random.randint(2, 200),
        "sentiment": "negative",
        "sentiment_score": round(random.uniform(-1.0, -0.55), 2),
    })

for post in neutral_posts:
    all_posts.append({
        "id": len(all_posts) + 1,
        "text": post,
        "platform": random.choice(["Twitter", "Instagram", "Facebook", "Reddit", "LinkedIn"]),
        "likes": random.randint(5, 300),
        "shares": random.randint(0, 50),
        "sentiment": "neutral",
        "sentiment_score": round(random.uniform(-0.15, 0.15), 2),
    })

# Shuffle the dataset
random.shuffle(all_posts)

# Fix IDs after shuffle
for i, post in enumerate(all_posts):
    post["id"] = i + 1

df = pd.DataFrame(all_posts)
df.to_csv("data/social_media_posts.csv", index=False)
print(f"✅ Dataset created: {len(df)} posts")
print(df["sentiment"].value_counts())
