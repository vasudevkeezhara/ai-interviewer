ai-interviewer/
│
├── backend/                         # FastAPI (Python)
│   ├── main.py                      # app entry, includes routers
│   ├── config.py                    # settings, ports, model paths
│   ├── requirements.txt
│   │
│   ├── api/                         # REST endpoints (GET/POST)
│   │   ├── auth.py                  # login/register (HR, candidate)
│   │   ├── interview.py             # create/start/end interview
│   │   └── report.py                # fetch HR report
│   │
│   ├── ws/                          # WebSocket endpoints (live data)
│   │   ├── interview_ws.py          # main live interview socket
│   │   └── vision_ws.py             # frames/landmarks from browser
│   │
│   ├── modules/                     # one folder per AI module
│   │   ├── stt/                     # speech-to-text
│   │   │   └── transcribe.py
│   │   ├── tts/                     # text-to-speech
│   │   │   └── speak.py
│   │   ├── llm/                     # interviewer brain
│   │   │   ├── interviewer.py
│   │   │   └── question_bank.json
│   │   ├── lipsync/                 # audio → visemes
│   │   │   └── visemes.py
│   │   ├── emotion/                 # emotion model
│   │   │   └── predict.py
│   │   ├── hands/                   # hand movement / fidgeting
│   │   │   └── analyze.py
│   │   ├── dress/                   # formal vs casual
│   │   │   └── classify.py
│   │   ├── confidence/              # combined confidence score
│   │   │   └── score.py
│   │   ├── liveness/                # human verification
│   │   │   └── verify.py
│   │   ├── english/                 # grammar + fluency score
│   │   │   └── evaluate.py
│   │   └── latency/                 # delay tracking
│   │       └── tracker.py
│   │
│   ├── orchestrator.py              # connects all modules per turn
│   │
│   ├── db/
│   │   ├── database.py
│   │   ├── models.py                # candidates, interviews, scores
│   │   └── schemas.py
│   │
│   └── trained_models/              # your .pt / .h5 files
│       ├── emotion.pt
│       ├── dress.pt
│       └── confidence.pkl
│
├── training/                        # Colab/Jupyter notebooks
│   ├── emotion_train.ipynb
│   ├── dress_train.ipynb
│   ├── confidence_train.ipynb
│   ├── english_train.ipynb
│   └── datasets/                    # (add to .gitignore, large)
│
├── frontend/                        # React or plain JS
│   ├── index.html
│   ├── package.json
│   └── src/
│       ├── pages/
│       │   ├── Login.jsx
│       │   ├── HRDashboard.jsx
│       │   ├── CandidateConsent.jsx
│       │   ├── Interview.jsx        # main interview screen
│       │   └── Report.jsx
│       ├── components/
│       │   ├── Avatar3D.jsx         # Three.js avatar + lip sync
│       │   ├── WebcamFeed.jsx
│       │   ├── LivenessCheck.jsx    # head-turn challenge
│       │   └── ScorePanel.jsx       # live scores + latency
│       ├── workers/
│       │   └── tracking.worker.js   # MediaPipe in a Web Worker
│       ├── services/
│       │   ├── api.js               # REST calls
│       │   └── socket.js            # WebSocket client
│       └── assets/
│           └── avatar.glb           # 3D model
│
├── docs/                            # report, diagrams, screenshots
├── .gitignore
└── README.md