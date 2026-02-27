# MoxieBuddy: WhatsApp Feedback Extraction Pipeline
## Transform messy WhatsApp chats into structured feedback

### What has been done till now:
### Problem: 
Design team posts ads in WhatsApp. Reviewers give feedback. we need to link feeback clearly with images/videos.

13,013 messages → 765 images/videos → 2,113 potential responses → 1,531 filtered → ~800 actionable

### Quick Stats
Coverage: 31-37% of images have feedback
Reviewers: Nikita (78%), Anmol (15%), rupika (7%)
Response speed: Median 35 minutes
Precision: ~60-75% (after partial manual verification)

## Project Structure

![alt text](image-1.png)

### Note: Other files in output/ and scripts/ are from trial-and-error experiments. Only use the three scripts above.

## Setup & Run

#### - git clone https://github.com/Ramsreyas/MoxieBuddy.git
#### - cd MoxieBuddy

### *Create virtual environment*
#### - python -m venv venv
#### - source venv/bin/activate   # Mac/Linux
#### *OR*
#### - venv\Scripts\activate      # Windows

### *Install dependencies*
#### - pip install -r requirements.txt

### *Add Your Data*
#### Export WhatsApp chat:
Save as _chat.txt in project root


## Run Pipeline
cd scripts

python step1_structural_recon.py     
python step2_hybrid_windowing.py      
python step3_enhanced_filtering.py

## Refer project structure above for more clarity of how my directory was structured
### Check Results

Open `output/step3_high_confidence.csv` — this is your clean dataset.

---

## How It Works

### **Step 1: Parse WhatsApp Export**

**Input:** `_chat.txt` (messy chat)  
**Output:** `step1_parsed_messages.csv` (13,013 structured rows)

Extracts: timestamp, sender, text, attachments

**Discovers:**
- 765 images posted by team
- 3,773 messages from reviewers
- Nikita = 77% of reviews

---

### **Step 2: Create Discussion Windows**

**Input:** Parsed messages  
**Output:** `step2_hybrid_responses.csv` (2,113 image-message pairs)

**Logic:**
```
For each image:
  window = from image timestamp to MIN(next image, +6 hours)
  capture ALL reviewer messages in window
```

**Why 6 hours?**
- 85% of responses happen within 3 hours
- Captures active discussion, avoids next-day noise

**Handles batches:**
- 47% of images posted in groups (2-7 images together)
- Detects "I like the second one" → links to image #2
- Flags ambiguous cases for manual review

**Output files:**
- `step2_hybrid_responses.csv` 
- `step2_hybrid_high_confidence.csv` 
- `step2_hybrid_batch_ambiguous.csv` 

---

### **Step 3: Filter Noise, Keep Feedback**

**Input:** 2,113 potential responses  
**Output:** `step3_filtered_responses.csv` (1,531 clean feedback)

**8 Filters:**
1. ≥10 characters
2. Not greeting ("good morning")
3. Not meta-chat ("when is deadline")
4. Not process comment ("we don't need X")
5. Not status ("I'm free now")
6. Not pure question ("Is this final?")
7. **Has feedback language** (367-word vocabulary)
8. **Is substantive** (≥20 chars OR strong words)

**Vocabulary includes:**
- Quality: good, bad, excellent, terrible
- Actions: fix, change, add, remove
- Emotions: love, hate, feels, vibe
- Directives: needs, must, should
- Comparisons: better, worse, prefer

**Results:**
- 72.5% pass all filters (1,531 / 2,113)
- 67.7% HIGH confidence (1,037 responses)
- 43% of images have usable feedback

**Output files:**
- `step3_filtered_responses.csv` 
- `step3_high_confidence.csv`
- `step3_batch_ambiguous_for_annotation.csv` - ~300 need manual work
- `step3_image_classifications.csv` - Which images have feedback

---

## Understanding the Output

### **Main File: `step3_high_confidence.csv`**

**Key columns:**
```
window_id              - Discussion window identifier
image_filename         - Which image (if not batch)
response_text          - The feedback message
response_sender        - Who gave feedback (Nikita/Anmol/rupika)
response_time_hours    - How fast they responded
confidence_level       - HIGH/MEDIUM/LOW
disambiguation_conf    - Can we link to specific image?
```
###  Known Issues & Limitations
#### 1. Batch Ambiguity (47% of images)
#### Problem: Multiple images posted together, feedback like "This looks good" → which one?
#### Current: Only 13% have ordinals ("second one")
#### Solution: Manually annotate step3_batch_ambiguous_for_annotation.csv (~300 rows, 2-3 hours)

#### 2. Precision ~60-75%
#### Some non-actionable reactions pass filters


## Taking Over This Project
### What You Need to Know:

#### Three scripts only: step1_structural_recon.py, step2_hybrid_windowing.py, step3_enhanced_filtering.py
#### Other scripts are trial and error can be useful as well.
#### Start with step3_high_confidence.csv for analysis
#### ~300 batch responses need manual work (see step3_batch_ambiguous_for_annotation.csv)

## Note: Check code comments in each script for more understanding!

### Output CSV files are regenerable, I was unable to add them in github. contact me if required
