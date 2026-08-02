🧩 Maze Runner AI

An Interactive Maze Solver using Q Learning Python and Pygame

📖 Overview

Maze Runner AI is an interactive reinforcement learning project that demonstrates how a Q Learning agent learns to solve randomly generated mazes through trial and error

The project combines

🎮 A fully interactive Pygame visualization

🤖 Reinforcement Learning using Q Learning

📊 Live training statistics

🔥 Animated player movement and particle effects

📈 Automatic graph generation after training

💾 Saving and loading of learned Q Tables

The application allows users to

Play the maze manually

Watch the AI learn

Watch the trained AI solve the maze

Replay the best path found during training

Compare the learned path against the optimal BFS solution

✨ Features

🎮 Interactive Modes

Human Play

AI Play Greedy Policy

Training Mode

Replay Best Solution

🧠 Reinforcement Learning

Implemented using Tabular Q Learning

Features include

Epsilon Greedy Exploration

Learning Rate Alpha

Discount Factor Gamma

Automatic Epsilon Decay

Reward Shaping

Wall Collision Penalties

Goal Rewards

Shortest Path Encouragement

🧩 Maze Generation

Random mazes are generated using

Recursive Backtracking Depth First Search

Every generated maze is guaranteed to have a valid path from start to finish

Supported maze sizes

🎨 Visualization

The project contains multiple animated visual effects including

Smooth player interpolation

Animated glowing player

Goal pulse animation

Particle explosion on success

Motion trail

Animated menu

Gradient background

Dynamic HUD

Live Q Value visualization

Heatmap visualization

📊 Statistics Generated

After training the program automatically exports

Training Metrics CSV

Q Table

Performance Graphs

Graphs include

Reward Curve

Success Rate

Steps Per Episode

Epsilon Decay

Q Value Heatmap

Path Length Comparison

🎮 Controls

Start Training

Human Mode

AI Play

Replay Best Path

Reset

Pause

Toggle Grid

Show Q Values

Toggle Heatmap

Toggle FPS

Increase Decrease Training Speed

Return to Menu

🧠 Q Learning Formula

The agent updates its Q values using

where

Alpha Learning Rate

Gamma Discount Factor

Reward

Current State

Action

📊 Training Outputs

After training completes the following files are automatically created

Metrics CSV

Stores

Episode

Reward

Steps

Success

Wall Hits

Epsilon

Q Updates

Exploration Rate

Graphs PNG

Contains

Reward Curve

Success Rate

Epsilon Decay

Q Heatmap

Path Comparison

Steps per Episode

Q Table NPY

Serialized Q Table that stores the learned policy

🚀 Technologies Used

Python

Pygame

NumPy

Matplotlib

💡 Future Improvements

Deep Q Network

Multiple RL Algorithms

Maze Editor

Random Obstacles

Multiple Goals

Save Load Game

Custom Maze Import

TensorBoard Integration

GPU Acceleration

Visualization

Multi Agent Reinforcement Learning

🤝 Contributing

Contributions are welcome

Feel free to

Fork the repository

Create a feature branch

Commit your changes

Open a Pull Request

👨‍💻 Author

Prince Kumar Singh

BTech Computer Science Engineering AI ML

Parul University

Interests

Artificial Intelligence

Machine Learning

Reinforcement Learning

Python Development

Computer Vision

Game Development
