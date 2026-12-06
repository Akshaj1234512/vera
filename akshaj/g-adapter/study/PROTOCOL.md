# Robot face perception study: protocol (draft v1)

Goal: learn how people read Kian's face **in conversation**, across actuator configurations. The data trains R
(the observer model in Speech.pdf) and evaluates G against the baseline. Design rules: context-grounded, blind,
standardized labels plus free description, balanced, quality-controlled.

## 1. Stimuli

Each stimulus is one **real conversational moment** from Seamless Interaction (test split, people never used in training).

- **Context (before the reaction):** about 5 s of the conversation audio (both people), plus a one-line transcript of
  what was just said, e.g. *Partner: "So how did you start writing?"*
- **Reaction:** about 3 s of Kian's face (audio continues), driven by one **source × method × configuration**:
  - source: the real person's own motion at that moment (the "intended" face)
  - method: B0 (direct mapping, no G) or G (best adapter)
  - configuration: full Kian / no neck / no brows / no brows or neck
- **Human reference:** the same moment with the real person's motion on full Kian through B0 (sets the ceiling).
- **Situations, balanced:** robot listening (partner mid-turn), robot just asked a question, robot speaking,
  turn change (robot about to speak), and a pause or silence. Chosen automatically from voice activity.

Round 1 (pilot): 30 moments × 4 configurations × 2 methods = 240 clips, plus 30 human references and about
10% repeated clips. Each rater sees a random subset of about 60 clips (about 20 minutes).

## 2. Labels (standardized)

Shown with a short guide and one example each before starting. All optional except Q1.

**Q1. Conversational function** (tick all that fit). Based on ISO 24617-2 dialogue-act dimensions and Chovil's (1991)
facial displays in conversation:

| Label | Definition shown to raters |
|---|---|
| Acknowledging / back-channel | "I'm following you" (like "mm-hm", a small nod) |
| Agreeing | "Yes, I agree" |
| Disagreeing / doubting | "I'm not sure about that" / "no" |
| Interested / engaged | paying close attention, wants to hear more |
| Confused / didn't understand | "what do you mean?" |
| Thinking / searching for words | working out what to say (e.g. a brief look up or away) |
| Wanting to speak | about to take the turn |
| Holding the turn | "I'm not done yet" |
| Giving the turn | "your turn" (often looks back at the partner) |
| Emphasizing | stressing a word or point |
| Avoiding eye contact / easing intensity | looking away to soften a moment |
| Distracted / disengaged | attention elsewhere |
| No clear signal | nothing in particular |
| Something else | describe in the text box |

**Q2. How positive or negative does the robot seem?** 1–7 (standard valence scale)
**Q3. How calm or excited?** 1–7 (standard arousal scale)
**Q4. How well does the robot's reaction fit this moment of the conversation?** 1–5
**Q5. How natural does the movement look?** 1–5
**Q6. Describe what the head is doing and why** (free text, always available)

**Pairwise task** (separate block): same moment and configuration, B0 and G in random left/right order.
"Which reaction fits this moment better?" (left / right / no difference) and "Which looks more natural?"

## 3. Procedure and bias control

- Raters never see the method, the configuration name, or the intended label.
- Random clip order per rater; methods counterbalanced left/right in the pairwise block.
- Short practice block (3 clips) with the label guide; practice answers are not used.
- Quality checks: about 10% repeated clips (consistency), a few unambiguous check clips (e.g. a clear nod after
  "do you agree?"). Raters with low consistency are excluded from analysis.
- Each clip gets at least 5 raters.
- Raters: people who don't know the project's designs. The project team pilots only.

## 4. Analysis

- Agreement between raters per label (Krippendorff's alpha); report it.
- Per configuration and method: how often each function is perceived, valence/arousal, fit and naturalness,
  each compared with the human reference.
- Pairwise: G-vs-B0 preference rate with confidence intervals, per configuration.
- R training: predict the distribution of ticked labels (and valence/arousal) from the robot's motion, the
  configuration and the conversational context; held out by conversation.

## 5. Ethics

Human-subjects data. For publication, get IRB approval or exemption before collecting the main round. The pilot with
the project team is for testing the protocol only. Store only anonymous rater ids; no names or emails.
