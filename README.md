# HMM-GMM Spoken Command Recognition

Assignment 7 submission package for Speech Processing.

## Files

- `hmm_gmm_spoken_command_recognition.py`: commented implementation.
- `HMM_GMM_Spoken_Command_Recognition_Report.docx`: consolidated report.
- `outputs/`: metrics, test predictions, confusion matrix and speech plots.
- `data/speech_commands/`: extracted Google Speech Commands dataset.

## Run

Install dependencies:

```powershell
pip install numpy scipy scikit-learn matplotlib pandas python-docx
```

Run the experiment:

```powershell
python hmm_gmm_spoken_command_recognition.py
```

Generate or refresh the report:

```powershell
python create_assignment_report.py
```

The generated recognition CSV contains the reference command, predicted command,
correct/wrong status and speaker hash for every test recording.
