"""
STEP 3: Semantic Filtering & Reference Detection
Filter out noise, detect feedback language, handle batch disambiguation.
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path


class SemanticFeedbackFilter:
    """
    Filter responses to identify real feedback vs noise.
    Handle batch disambiguation and confidence scoring.
    """
    
    def __init__(self, responses_df, messages_df, batches_df):
        self.responses_df = responses_df.copy()
        self.messages_df = messages_df.copy()
        self.batches_df = batches_df.copy()
        
        # Define feedback vocabularies
        self.feedback_negative = [
            'not', "don't", "doesn't", 'too', 'needs', 'need', 'fix', 'change',
            'remove', 'unclear', 'confusing', 'bad', 'wrong', 'issue', 'problem',
            'weak', 'poor', 'avoid', "can't", "won't", 'missing', 'lacks',
            'better', 'improve', 'unclear', 'hard to', 'difficult', "isn't"
        ]
        
        self.feedback_positive = [
            'good', 'like', 'love', 'perfect', 'great', 'works', 'excellent',
            'nice', 'beautiful', 'clean', 'clear', 'strong', 'effective',
            'prefer', 'best', 'better', 'approved', 'yes', 'looks good'
        ]
        
        self.feedback_suggestions = [
            'make', 'try', 'use', 'add', 'should', 'could', 'would',
            'consider', 'maybe', 'suggest', 'recommend', 'think',
            'instead', 'rather', 'what if', 'how about'
        ]
        
        # Reference words
        self.pronouns = ['this', 'that', 'these', 'those', 'it']
        self.ordinals = [
            'first', 'second', 'third', 'fourth', 'fifth', 'last',
            '1st', '2nd', '3rd', '4th', '5th',
            'one', 'two', 'three', 'four', 'five'
        ]
        self.descriptors = ['image', 'ad', 'version', 'one', 'option', 'design']
        
        # Noise patterns
        self.greetings = [
            'good morning', 'good night', 'good evening', 'hello', 'hi everyone',
            'hey everyone', 'gm ', 'gn ', ' gm', ' gn'
        ]
        
        self.meta_chat = [
            'when is', 'what time', 'who is', 'where is', 'can someone',
            'does anyone', 'deadline', 'meeting', 'call', 'zoom'
        ]
        
        print("✅ Initialized semantic filter")
        print(f"   Loaded {len(self.responses_df)} responses to filter")
        print()
    
    
    def apply_filters(self):
        """
        Apply all filters and score responses.
        """
        print("="*80)
        print("STEP 3A: RESPONSE FILTERING")
        print("="*80)
        print()
        
        # Create filter flags
        self.responses_df['text_lower'] = self.responses_df['response_text'].str.lower()
        
        # Filter 1: Text length (>10 chars)
        self.responses_df['pass_length'] = self.responses_df['response_text'].str.len() >= 10
        
        # Filter 2: Not a greeting
        self.responses_df['is_greeting'] = self.responses_df['text_lower'].apply(
            lambda x: any(greet in x for greet in self.greetings)
        )
        self.responses_df['pass_greeting'] = ~self.responses_df['is_greeting']
        
        # Filter 3: Not meta chat
        self.responses_df['is_meta'] = self.responses_df['text_lower'].apply(
            lambda x: any(meta in x for meta in self.meta_chat)
        )
        self.responses_df['pass_meta'] = ~self.responses_df['is_meta']
        
        # Filter 4: Contains feedback language
        self.responses_df['has_negative_feedback'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.feedback_negative)
        )
        self.responses_df['has_positive_feedback'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.feedback_positive)
        )
        self.responses_df['has_suggestion'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.feedback_suggestions)
        )
        self.responses_df['has_feedback_language'] = (
            self.responses_df['has_negative_feedback'] |
            self.responses_df['has_positive_feedback'] |
            self.responses_df['has_suggestion']
        )
        
        # Filter 5: Pure question (ends with ? but no feedback)
        self.responses_df['is_pure_question'] = (
            self.responses_df['response_text'].str.endswith('?') &
            ~self.responses_df['has_feedback_language']
        )
        self.responses_df['pass_question'] = ~self.responses_df['is_pure_question']
        
        # Filter 6: Time-based
        self.responses_df['pass_time_24h'] = self.responses_df['response_time_hours'] <= 24
        self.responses_df['within_6h'] = self.responses_df['response_time_hours'] <= 6
        self.responses_df['within_12h'] = self.responses_df['response_time_hours'] <= 12
        
        # Reference detection
        self.responses_df['has_pronoun'] = self.responses_df['text_lower'].apply(
            lambda x: any(f' {pron} ' in f' {x} ' for pron in self.pronouns)
        )
        self.responses_df['has_ordinal'] = self.responses_df['text_lower'].apply(
            lambda x: any(f' {ord} ' in f' {x} ' or f'{ord} ' in x for ord in self.ordinals)
        )
        self.responses_df['has_descriptor'] = self.responses_df['text_lower'].apply(
            lambda x: any(desc in x for desc in self.descriptors)
        )
        self.responses_df['has_reference'] = (
            self.responses_df['has_pronoun'] |
            self.responses_df['has_ordinal'] |
            self.responses_df['has_descriptor']
        )
        
        # Combined filter: PASS if all core filters pass
        self.responses_df['passes_all_filters'] = (
            self.responses_df['pass_length'] &
            self.responses_df['pass_greeting'] &
            self.responses_df['pass_meta'] &
            self.responses_df['pass_question'] &
            self.responses_df['pass_time_24h'] &
            self.responses_df['has_feedback_language']  # Must have feedback language
        )
        
        # Report filtering results
        print("📊 FILTER RESULTS")
        print("-" * 80)
        
        total = len(self.responses_df)
        
        print(f"Total responses analyzed: {total}")
        print()
        print("Filter breakdown:")
        print(f"  ✓ Pass length (≥10 chars):        {self.responses_df['pass_length'].sum()} ({self.responses_df['pass_length'].sum()/total*100:.1f}%)")
        print(f"  ✓ Pass greeting filter:           {self.responses_df['pass_greeting'].sum()} ({self.responses_df['pass_greeting'].sum()/total*100:.1f}%)")
        print(f"  ✓ Pass meta-chat filter:          {self.responses_df['pass_meta'].sum()} ({self.responses_df['pass_meta'].sum()/total*100:.1f}%)")
        print(f"  ✓ Pass question filter:           {self.responses_df['pass_question'].sum()} ({self.responses_df['pass_question'].sum()/total*100:.1f}%)")
        print(f"  ✓ Pass time filter (≤24h):        {self.responses_df['pass_time_24h'].sum()} ({self.responses_df['pass_time_24h'].sum()/total*100:.1f}%)")
        print(f"  ✓ Contains feedback language:     {self.responses_df['has_feedback_language'].sum()} ({self.responses_df['has_feedback_language'].sum()/total*100:.1f}%)")
        print()
        print(f"✅ PASS ALL FILTERS: {self.responses_df['passes_all_filters'].sum()} ({self.responses_df['passes_all_filters'].sum()/total*100:.1f}%)")
        print(f"❌ REJECTED: {(~self.responses_df['passes_all_filters']).sum()} ({(~self.responses_df['passes_all_filters']).sum()/total*100:.1f}%)")
        
        print()
        print()
        
        # Reference detection stats
        print("🔍 REFERENCE DETECTION")
        print("-" * 80)
        
        filtered = self.responses_df[self.responses_df['passes_all_filters']]
        
        if len(filtered) > 0:
            print(f"Among {len(filtered)} filtered responses:")
            print(f"  Contains pronoun (this/that/it):   {filtered['has_pronoun'].sum()} ({filtered['has_pronoun'].sum()/len(filtered)*100:.1f}%)")
            print(f"  Contains ordinal (first/second):   {filtered['has_ordinal'].sum()} ({filtered['has_ordinal'].sum()/len(filtered)*100:.1f}%)")
            print(f"  Contains descriptor (image/ad):    {filtered['has_descriptor'].sum()} ({filtered['has_descriptor'].sum()/len(filtered)*100:.1f}%)")
            print(f"  Has ANY reference:                 {filtered['has_reference'].sum()} ({filtered['has_reference'].sum()/len(filtered)*100:.1f}%)")
        
        print()
        print()
        
        # Feedback type distribution
        print("💬 FEEDBACK TYPE DISTRIBUTION")
        print("-" * 80)
        
        if len(filtered) > 0:
            print(f"Among {len(filtered)} filtered responses:")
            print(f"  Negative feedback: {filtered['has_negative_feedback'].sum()} ({filtered['has_negative_feedback'].sum()/len(filtered)*100:.1f}%)")
            print(f"  Positive feedback: {filtered['has_positive_feedback'].sum()} ({filtered['has_positive_feedback'].sum()/len(filtered)*100:.1f}%)")
            print(f"  Suggestions:       {filtered['has_suggestion'].sum()} ({filtered['has_suggestion'].sum()/len(filtered)*100:.1f}%)")
        
        print()
        print()
    
    
    def assign_confidence_scores(self):
        """
        Assign confidence scores based on timing and reference quality.
        """
        print("="*80)
        print("STEP 3B: CONFIDENCE SCORING")
        print("="*80)
        print()
        
        # Only score responses that passed filters
        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()
        
        def calculate_confidence(row):
            score = 0
            reasons = []
            
            # Time-based scoring
            if row['within_6h']:
                score += 3
                reasons.append("within_6h")
            elif row['within_12h']:
                score += 2
                reasons.append("within_12h")
            else:  # within 24h
                score += 1
                reasons.append("within_24h")
            
            # Reference-based scoring
            if row['has_ordinal']:
                score += 2
                reasons.append("has_ordinal")
            elif row['has_pronoun']:
                score += 1
                reasons.append("has_pronoun")
            elif row['has_descriptor']:
                score += 1
                reasons.append("has_descriptor")
            
            # Feedback strength
            if row['has_negative_feedback'] or row['has_positive_feedback']:
                score += 1
                reasons.append("clear_sentiment")
            
            # Classify confidence
            if score >= 5:
                confidence = "HIGH"
            elif score >= 3:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"
            
            return pd.Series({
                'confidence_score': score,
                'confidence_level': confidence,
                'confidence_reasons': ', '.join(reasons)
            })
        
        confidence_data = filtered.apply(calculate_confidence, axis=1)
        filtered = pd.concat([filtered, confidence_data], axis=1)
        
        # Update main dataframe
        for col in ['confidence_score', 'confidence_level', 'confidence_reasons']:
            self.responses_df[col] = None
        
        self.responses_df.loc[filtered.index, 'confidence_score'] = filtered['confidence_score']
        self.responses_df.loc[filtered.index, 'confidence_level'] = filtered['confidence_level']
        self.responses_df.loc[filtered.index, 'confidence_reasons'] = filtered['confidence_reasons']
        
        # Report confidence distribution
        print("📊 CONFIDENCE DISTRIBUTION")
        print("-" * 80)
        
        conf_dist = filtered['confidence_level'].value_counts()
        total_filtered = len(filtered)
        
        for level in ['HIGH', 'MEDIUM', 'LOW']:
            count = conf_dist.get(level, 0)
            pct = (count / total_filtered * 100) if total_filtered > 0 else 0
            print(f"{level:8s}: {count:4d} ({pct:5.1f}%)")
        
        print()
        print()
    
    
    def classify_images(self):
        """
        Classify each image based on linkage quality.
        """
        print("="*80)
        print("STEP 3C: IMAGE CLASSIFICATION")
        print("="*80)
        print()
        
        # Get filtered responses
        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()
        
        # Get unique images
        all_images = self.responses_df['image_line_number'].unique()
        
        image_classifications = []
        
        for img_line in all_images:
            img_responses = filtered[filtered['image_line_number'] == img_line]
            
            if len(img_responses) == 0:
                classification = "NO_LINKAGE"
                best_confidence = None
                num_responses = 0
            else:
                num_responses = len(img_responses)
                
                # Get best confidence level
                if (img_responses['confidence_level'] == 'HIGH').any():
                    classification = "HIGH_QUALITY"
                    best_confidence = "HIGH"
                elif (img_responses['confidence_level'] == 'MEDIUM').any():
                    classification = "MEDIUM_QUALITY"
                    best_confidence = "MEDIUM"
                else:
                    classification = "LOW_QUALITY"
                    best_confidence = "LOW"
            
            # Get image info
            img_info = self.responses_df[self.responses_df['image_line_number'] == img_line].iloc[0]
            
            image_classifications.append({
                'image_line_number': img_line,
                'image_filename': img_info['image_filename'],
                'image_sender': img_info['image_sender'],
                'image_timestamp': img_info['image_timestamp'],
                'classification': classification,
                'best_confidence': best_confidence,
                'num_filtered_responses': num_responses
            })
        
        self.image_classification_df = pd.DataFrame(image_classifications)
        
        # Report classification distribution
        print("📊 IMAGE CLASSIFICATION DISTRIBUTION")
        print("-" * 80)
        
        total_images = len(self.image_classification_df)
        class_dist = self.image_classification_df['classification'].value_counts()
        
        for cls in ['HIGH_QUALITY', 'MEDIUM_QUALITY', 'LOW_QUALITY', 'NO_LINKAGE']:
            count = class_dist.get(cls, 0)
            pct = (count / total_images * 100) if total_images > 0 else 0
            print(f"{cls:15s}: {count:4d} ({pct:5.1f}%)")
        
        print()
        print(f"Total usable (HIGH + MEDIUM): {class_dist.get('HIGH_QUALITY', 0) + class_dist.get('MEDIUM_QUALITY', 0)} ({(class_dist.get('HIGH_QUALITY', 0) + class_dist.get('MEDIUM_QUALITY', 0))/total_images*100:.1f}%)")
        
        print()
        print()
    
    
    def show_samples(self):
        """
        Show sample responses for manual verification.
        """
        print("="*80)
        print("STEP 3D: SAMPLE VERIFICATION")
        print("="*80)
        print()
        
        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()
        rejected = self.responses_df[~self.responses_df['passes_all_filters']].copy()
        
        # Show HIGH confidence samples
        high_conf = filtered[filtered['confidence_level'] == 'HIGH']
        
        if len(high_conf) > 0:
            print("✅ SAMPLE HIGH-CONFIDENCE LINKAGES (Manual verification needed)")
            print("-" * 80)
            print("(Check: Are these actually good feedback?)")
            print()
            
            samples = high_conf.sample(min(10, len(high_conf)))
            
            for idx, row in samples.iterrows():
                print(f"Image: {row['image_filename']}")
                print(f"  Posted by: {row['image_sender']}")
                print(f"  Reviewer: {row['reviewer']} (after {row['response_time_hours']:.1f}h)")
                print(f"  Confidence: {row['confidence_level']} (score: {row['confidence_score']})")
                print(f"  Text: \"{row['response_text'][:120]}\"")
                print()
        
        # Show rejected samples
        if len(rejected) > 0:
            print()
            print("❌ SAMPLE REJECTED RESPONSES (Verify we filtered correctly)")
            print("-" * 80)
            print("(Check: Should these have been kept?)")
            print()
            
            samples = rejected.sample(min(10, len(rejected)))
            
            for idx, row in samples.iterrows():
                reasons = []
                if not row['pass_length']: reasons.append("too_short")
                if row['is_greeting']: reasons.append("greeting")
                if row['is_meta']: reasons.append("meta_chat")
                if row['is_pure_question']: reasons.append("pure_question")
                if not row['pass_time_24h']: reasons.append("too_delayed")
                if not row['has_feedback_language']: reasons.append("no_feedback_words")
                
                print(f"Image: {row['image_filename']}")
                print(f"  Reviewer: {row['reviewer']} (after {row['response_time_hours']:.1f}h)")
                print(f"  Rejected because: {', '.join(reasons)}")
                print(f"  Text: \"{row['response_text'][:120]}\"")
                print()
        
        print()
    
    
    def export_results(self, output_dir='../output'):
        """
        Export filtered results.
        """
        Path(output_dir).mkdir(exist_ok=True)
        
        print("="*80)
        print("EXPORTING RESULTS")
        print("="*80)
        print()
        
        # Export all responses with filter flags
        self.responses_df.to_csv(
            f'{output_dir}/step3_all_responses_filtered.csv',
            index=False
        )
        print(f"✅ step3_all_responses_filtered.csv ({len(self.responses_df)} rows)")
        
        # Export only passing responses
        filtered = self.responses_df[self.responses_df['passes_all_filters']]
        filtered.to_csv(
            f'{output_dir}/step3_filtered_responses.csv',
            index=False
        )
        print(f"✅ step3_filtered_responses.csv ({len(filtered)} rows)")
        
        # Export high-quality only
        high_quality = filtered[filtered['confidence_level'] == 'HIGH']
        high_quality.to_csv(
            f'{output_dir}/step3_high_quality_responses.csv',
            index=False
        )
        print(f"✅ step3_high_quality_responses.csv ({len(high_quality)} rows)")
        
        # Export image classifications
        if hasattr(self, 'image_classification_df'):
            self.image_classification_df.to_csv(
                f'{output_dir}/step3_image_classifications.csv',
                index=False
            )
            print(f"✅ step3_image_classifications.csv ({len(self.image_classification_df)} rows)")
        
        print()


if __name__ == "__main__":
    print("="*80)
    print("STEP 3: SEMANTIC FILTERING & REFERENCE DETECTION")
    print("="*80)
    print()
    
    # Load data from Step 2
    responses_df = pd.read_csv('../output/step2_narrowed_responses.csv', parse_dates=['image_timestamp', 'response_timestamp'])
    messages_df = pd.read_csv('../output/step1_parsed_messages.csv', parse_dates=['timestamp'])
    batches_df = pd.read_csv('../output/step2_narrowed_batches.csv', parse_dates=['start_time', 'end_time'])
    
    # Initialize filter
    filter_engine = SemanticFeedbackFilter(responses_df, messages_df, batches_df)
    
    # Run filtering
    filter_engine.apply_filters()
    filter_engine.assign_confidence_scores()
    filter_engine.classify_images()
    filter_engine.show_samples()
    
    # Export
    filter_engine.export_results()
    
    print("="*80)
    print("✅ STEP 3 COMPLETE")
    print("="*80)
    print()
    print("WHAT WE LEARNED:")
    print("  • How many responses are real feedback vs noise")
    print("  • Which responses have explicit references")
    print("  • Confidence levels for each linkage")
    print("  • Classification of all images (high/medium/low/none)")
    print()
    print("NEXT ACTIONS:")
    print("  1. Review the sample outputs above")
    print("  2. Check step3_high_quality_responses.csv")
    print("  3. Verify 10-20 random HIGH-confidence linkages manually")
    print("  4. If precision is good (70%+), proceed to Step 4")
    print("  5. If precision is low, adjust filters and re-run")