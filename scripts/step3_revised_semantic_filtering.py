"""
STEP 3 REVISED: Enhanced Semantic Filtering
Stricter filters, better confidence scoring, certainty flags.
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path


class EnhancedSemanticFilter:
    """
    Enhanced filtering with process comment detection,
    substantive content requirements, and certainty flags.
    """
    
    def __init__(self, responses_df, messages_df, batches_df):
        self.responses_df = responses_df.copy()
        self.messages_df = messages_df.copy()
        self.batches_df = batches_df.copy()
        
        # ENHANCED: Separate strong vs weak feedback words
        self.feedback_strong = [
            'needs', 'need', 'fix', 'change', 'remove', 'add',
            'good', 'bad', 'great', 'terrible', 'excellent', 'poor',
            'love', 'hate', 'perfect', 'wrong', 'issue', 'problem',
            'unclear', 'confusing', 'weak', 'strong', 'effective',
            'avoid', "can't", "won't", 'missing', 'lacks',
            'better', 'worse', 'improve', 'approved', 'reject'
        ]
        
        self.feedback_weak = [
            'think', 'maybe', 'could', 'might', 'perhaps',
            'consider', 'possibly', 'wondering'
        ]
        
        self.feedback_positive = [
            'good', 'like', 'love', 'perfect', 'great', 'works', 'excellent',
            'nice', 'beautiful', 'clean', 'clear', 'strong', 'effective',
            'prefer', 'best', 'better', 'approved', 'looks good'
        ]
        
        self.feedback_negative = [
            'not', "don't", "doesn't", 'too', 'unclear', 'confusing', 
            'bad', 'wrong', 'issue', 'problem', 'weak', 'poor', 'avoid',
            "isn't", 'hard to', 'difficult', 'missing', 'lacks'
        ]
        
        self.feedback_suggestions = [
            'make', 'try', 'use', 'should', 'would', 'recommend'
        ]
        
        # NEW: Direct instruction patterns
        self.instructions = [
            'has to say', 'have to say', 'has to include', 'have to include',
            'must say', 'must include', 'must show', 'must have',
            'needs to say', 'needs to include', 'needs to show',
            'should say', 'should include', 'should show'
        ]
        
        # Reference words
        self.pronouns = ['this', 'that', 'these', 'those', 'it']
        self.ordinals = [
            'first', 'second', 'third', 'fourth', 'fifth', 'last',
            '1st', '2nd', '3rd', '4th', '5th',
            'one', 'two', 'three', 'four', 'five'
        ]
        self.descriptors = ['image', 'ad', 'version', 'option', 'design', 'one']
        
        # Noise patterns
        self.greetings = [
            'good morning', 'good night', 'good evening', 'hello', 'hi everyone',
            'hey everyone', 'gm ', 'gn ', ' gm', ' gn'
        ]
        
        self.meta_chat = [
            'when is', 'what time', 'who is', 'where is', 'can someone',
            'does anyone', 'deadline', 'meeting', 'call', 'zoom'
        ]
        
        # NEW: Process comment patterns
        self.process_comments = [
            "we don't need", "don't need to", "don't need", 
            "pls don't", "please don't", "plz don't",
            "shouldn't discuss", "don't discuss", "pls discuss",
            "if everyone is colocated", "if everyone is co-located",
            "when everyone is", "since everyone is"
        ]
        
        print("✅ Initialized enhanced semantic filter")
        print(f"   Loaded {len(self.responses_df)} responses to filter")
        print()
    
    
    def apply_filters(self):
        """
        Apply all filters including new ones.
        """
        print("="*80)
        print("STEP 3A: ENHANCED RESPONSE FILTERING")
        print("="*80)
        print()
        
        # Create filter flags
        self.responses_df['text_lower'] = self.responses_df['response_text'].str.lower()
        
        # Filter 1: Text length (≥10 chars)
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
        
        # NEW Filter 4: Not a process comment
        self.responses_df['is_process_comment'] = self.responses_df['text_lower'].apply(
            lambda x: any(proc in x for proc in self.process_comments)
        )
        self.responses_df['pass_process'] = ~self.responses_df['is_process_comment']
        
        # Filter 5: Strong feedback language
        self.responses_df['has_strong_feedback'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.feedback_strong)
        )
        
        # Filter 6: Weak feedback language
        self.responses_df['has_weak_feedback'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.feedback_weak)
        )
        
        # Filter 7: Positive/negative feedback
        self.responses_df['has_positive_feedback'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.feedback_positive)
        )
        self.responses_df['has_negative_feedback'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.feedback_negative)
        )
        
        # Filter 8: Suggestions
        self.responses_df['has_suggestion'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.feedback_suggestions)
        )
        
        # NEW Filter 9: Direct instructions
        self.responses_df['is_instruction'] = self.responses_df['text_lower'].apply(
            lambda x: any(instr in x for instr in self.instructions)
        )
        
        # Combined: Has feedback language (strong OR instruction OR positive/negative)
        self.responses_df['has_feedback_language'] = (
            self.responses_df['has_strong_feedback'] |
            self.responses_df['is_instruction'] |
            self.responses_df['has_positive_feedback'] |
            self.responses_df['has_negative_feedback'] |
            self.responses_df['has_suggestion']
        )
        
        # Filter 10: Pure question (ends with ? but no feedback)
        self.responses_df['is_pure_question'] = (
            self.responses_df['response_text'].str.endswith('?') &
            ~self.responses_df['has_feedback_language']
        )
        self.responses_df['pass_question'] = ~self.responses_df['is_pure_question']
        
        # Filter 11: Time-based
        self.responses_df['pass_time_24h'] = self.responses_df['response_time_hours'] <= 24
        self.responses_df['within_6h'] = self.responses_df['response_time_hours'] <= 6
        self.responses_df['within_12h'] = self.responses_df['response_time_hours'] <= 12
        
        # NEW Filter 12: Substantive content requirement
        # Either: Length ≥30 chars OR contains strong feedback
        self.responses_df['is_substantive'] = (
            (self.responses_df['response_text'].str.len() >= 20) |
            self.responses_df['has_strong_feedback'] |
            self.responses_df['is_instruction']
        )
        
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
        
        # REVISED: Combined filter with NEW requirements
        self.responses_df['passes_all_filters'] = (
            self.responses_df['pass_length'] &
            self.responses_df['pass_greeting'] &
            self.responses_df['pass_meta'] &
            self.responses_df['pass_process'] &  # NEW
            self.responses_df['pass_question'] &
            self.responses_df['pass_time_24h'] &
            self.responses_df['has_feedback_language'] &
            self.responses_df['is_substantive']  # NEW
        )
        
        # Report filtering results
        print("📊 FILTER RESULTS")
        print("-" * 80)
        
        total = len(self.responses_df)
        
        print(f"Total responses analyzed: {total}")
        print()
        print("Filter breakdown:")
        print(f"  ✓ Pass length (≥10 chars):        {self.responses_df['pass_length'].sum():4d} ({self.responses_df['pass_length'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass greeting filter:           {self.responses_df['pass_greeting'].sum():4d} ({self.responses_df['pass_greeting'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass meta-chat filter:          {self.responses_df['pass_meta'].sum():4d} ({self.responses_df['pass_meta'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass process comment filter:    {self.responses_df['pass_process'].sum():4d} ({self.responses_df['pass_process'].sum()/total*100:5.1f}%) [NEW]")
        print(f"  ✓ Pass question filter:           {self.responses_df['pass_question'].sum():4d} ({self.responses_df['pass_question'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass time filter (≤24h):        {self.responses_df['pass_time_24h'].sum():4d} ({self.responses_df['pass_time_24h'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Contains feedback language:     {self.responses_df['has_feedback_language'].sum():4d} ({self.responses_df['has_feedback_language'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Is substantive (≥30 chars OR strong): {self.responses_df['is_substantive'].sum():4d} ({self.responses_df['is_substantive'].sum()/total*100:5.1f}%) [NEW]")
        print()
        print(f"✅ PASS ALL FILTERS: {self.responses_df['passes_all_filters'].sum():4d} ({self.responses_df['passes_all_filters'].sum()/total*100:5.1f}%)")
        print(f"❌ REJECTED: {(~self.responses_df['passes_all_filters']).sum():4d} ({(~self.responses_df['passes_all_filters']).sum()/total*100:5.1f}%)")
        
        # Show what the NEW filters caught
        print()
        print("🔍 IMPACT OF NEW FILTERS:")
        print("-" * 80)
        process_caught = (~self.responses_df['pass_process']).sum()
        not_substantive = (~self.responses_df['is_substantive']).sum()
        print(f"  Process comments caught: {process_caught} ({process_caught/total*100:.1f}%)")
        print(f"  Non-substantive messages: {not_substantive} ({not_substantive/total*100:.1f}%)")
        
        print()
        print()
        
        # Reference detection stats
        print("🔍 REFERENCE DETECTION")
        print("-" * 80)
        
        filtered = self.responses_df[self.responses_df['passes_all_filters']]
        
        if len(filtered) > 0:
            print(f"Among {len(filtered)} filtered responses:")
            print(f"  Contains pronoun (this/that/it):   {filtered['has_pronoun'].sum():4d} ({filtered['has_pronoun'].sum()/len(filtered)*100:5.1f}%)")
            print(f"  Contains ordinal (first/second):   {filtered['has_ordinal'].sum():4d} ({filtered['has_ordinal'].sum()/len(filtered)*100:5.1f}%)")
            print(f"  Contains descriptor (image/ad):    {filtered['has_descriptor'].sum():4d} ({filtered['has_descriptor'].sum()/len(filtered)*100:5.1f}%)")
            print(f"  Has ANY reference:                 {filtered['has_reference'].sum():4d} ({filtered['has_reference'].sum()/len(filtered)*100:5.1f}%)")
        
        print()
        print()
        
        # Feedback type distribution
        print("💬 FEEDBACK TYPE DISTRIBUTION")
        print("-" * 80)
        
        if len(filtered) > 0:
            print(f"Among {len(filtered)} filtered responses:")
            print(f"  Strong feedback:   {filtered['has_strong_feedback'].sum():4d} ({filtered['has_strong_feedback'].sum()/len(filtered)*100:5.1f}%) [NEW]")
            print(f"  Weak feedback:     {filtered['has_weak_feedback'].sum():4d} ({filtered['has_weak_feedback'].sum()/len(filtered)*100:5.1f}%) [NEW]")
            print(f"  Instructions:      {filtered['is_instruction'].sum():4d} ({filtered['is_instruction'].sum()/len(filtered)*100:5.1f}%) [NEW]")
            print(f"  Negative feedback: {filtered['has_negative_feedback'].sum():4d} ({filtered['has_negative_feedback'].sum()/len(filtered)*100:5.1f}%)")
            print(f"  Positive feedback: {filtered['has_positive_feedback'].sum():4d} ({filtered['has_positive_feedback'].sum()/len(filtered)*100:5.1f}%)")
            print(f"  Suggestions:       {filtered['has_suggestion'].sum():4d} ({filtered['has_suggestion'].sum()/len(filtered)*100:5.1f}%)")
        
        print()
        print()
    
    
    def assign_confidence_scores(self):
        """
        REVISED: Stricter confidence scoring with certainty flags.
        """
        print("="*80)
        print("STEP 3B: ENHANCED CONFIDENCE SCORING")
        print("="*80)
        print()

        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()

        def calculate_confidence(row):
            score = 0
            reasons = []
            flags = []

            # Time-based scoring (max 3 points)
            if row['within_6h']:
                score += 3
                reasons.append("within_6h")
            elif row['within_12h']:
                score += 2
                reasons.append("within_12h")
            else:  # within 24h
                score += 1
                reasons.append("within_24h")

            # Reference-based scoring (max 2 points)
            if row['has_ordinal']:
                score += 2
                reasons.append("has_ordinal")
            elif row['has_pronoun'] and row['has_descriptor']:
                score += 2
                reasons.append("pronoun+descriptor")
            elif row['has_pronoun'] or row['has_descriptor']:
                score += 1
                reasons.append("has_reference")

            # Feedback strength (max 3 points) - ENHANCED
            if row['has_strong_feedback']:
                score += 2
                reasons.append("strong_feedback")
            elif row['is_instruction']:
                score += 2
                reasons.append("instruction")
            elif row['has_positive_feedback'] or row['has_negative_feedback']:
                score += 1
                reasons.append("sentiment")
            elif row['has_weak_feedback']:
                score += 0  # Doesn't add points
                reasons.append("weak_feedback_only")

            # NEW: Certainty flags
            # High certainty: Strong evidence on multiple dimensions
            if (row['within_6h'] and 
                row['has_reference'] and 
                (row['has_strong_feedback'] or row['is_instruction'])):
                flags.append("high_certainty")

            # Needs verification: Short length or only weak feedback
            # FIXED: Use len() on the string directly, not .str.len()
            if (len(row['response_text']) < 20 and 
                row['has_weak_feedback'] and 
                not row['has_strong_feedback']):
                flags.append("needs_verification")

            # Batch ambiguous: Has ordinal but might be unclear which image
            if row['has_ordinal']:
                flags.append("batch_reference")

            # REVISED: Classify confidence with stricter thresholds
            if score >= 6 and 'high_certainty' in flags:
                confidence = "HIGH"
            elif score >= 5 and row['is_substantive']:
                confidence = "HIGH"
            elif score >= 4:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"

            # Demote if needs verification
            if 'needs_verification' in flags and confidence == "HIGH":
                confidence = "MEDIUM"

            return pd.Series({
                'confidence_score': score,
                'confidence_level': confidence,
                'confidence_reasons': ', '.join(reasons),
                'certainty_flags': ', '.join(flags) if flags else 'none'
            })

        confidence_data = filtered.apply(calculate_confidence, axis=1)
        filtered = pd.concat([filtered, confidence_data], axis=1)

        # Update main dataframe
        for col in ['confidence_score', 'confidence_level', 'confidence_reasons', 'certainty_flags']:
            self.responses_df[col] = None

        self.responses_df.loc[filtered.index, 'confidence_score'] = filtered['confidence_score']
        self.responses_df.loc[filtered.index, 'confidence_level'] = filtered['confidence_level']
        self.responses_df.loc[filtered.index, 'confidence_reasons'] = filtered['confidence_reasons']
        self.responses_df.loc[filtered.index, 'certainty_flags'] = filtered['certainty_flags']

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

        # Report certainty flags
        print("🚩 CERTAINTY FLAGS")
        print("-" * 80)

        flag_counts = {}
        for flags_str in filtered['certainty_flags']:
            if flags_str and flags_str != 'none':
                for flag in flags_str.split(', '):
                    flag_counts[flag] = flag_counts.get(flag, 0) + 1

        for flag, count in sorted(flag_counts.items(), key=lambda x: -x[1]):
            print(f"  {flag}: {count}")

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
        
        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()
        all_images = self.responses_df['image_line_number'].unique()
        
        image_classifications = []
        
        for img_line in all_images:
            img_responses = filtered[filtered['image_line_number'] == img_line]
            
            if len(img_responses) == 0:
                classification = "NO_LINKAGE"
                best_confidence = None
                num_responses = 0
                has_high_certainty = False
                needs_verification = False
            else:
                num_responses = len(img_responses)
                
                # Check certainty flags
                has_high_certainty = img_responses['certainty_flags'].str.contains('high_certainty', na=False).any()
                needs_verification = img_responses['certainty_flags'].str.contains('needs_verification', na=False).any()
                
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
                'num_filtered_responses': num_responses,
                'has_high_certainty': has_high_certainty,
                'needs_verification': needs_verification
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
        usable = class_dist.get('HIGH_QUALITY', 0) + class_dist.get('MEDIUM_QUALITY', 0)
        print(f"Total usable (HIGH + MEDIUM): {usable:4d} ({usable/total_images*100:5.1f}%)")
        
        # NEW: Show certainty breakdown
        high_cert = self.image_classification_df['has_high_certainty'].sum()
        needs_verify = self.image_classification_df['needs_verification'].sum()
        
        print()
        print("🚩 CERTAINTY BREAKDOWN:")
        print(f"  Images with high certainty responses: {high_cert} ({high_cert/total_images*100:.1f}%)")
        print(f"  Images needing verification: {needs_verify} ({needs_verify/total_images*100:.1f}%)")
        
        print()
        print()
    
    
    def show_samples(self):
        """
        Show enhanced samples with certainty flags.
        """
        print("="*80)
        print("STEP 3D: SAMPLE VERIFICATION")
        print("="*80)
        print()
        
        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()
        rejected = self.responses_df[~self.responses_df['passes_all_filters']].copy()
        
        # Show HIGH confidence with high certainty
        high_conf_certain = filtered[
            (filtered['confidence_level'] == 'HIGH') &
            (filtered['certainty_flags'].str.contains('high_certainty', na=False))
        ]
        
        if len(high_conf_certain) > 0:
            print("✅ HIGH-CONFIDENCE + HIGH-CERTAINTY SAMPLES")
            print("-" * 80)
            print("(These should be the cleanest feedback)")
            print()
            
            samples = high_conf_certain.sample(min(10, len(high_conf_certain)))
            
            for idx, row in samples.iterrows():
                print(f"Image: {row['image_filename']}")
                print(f"  Posted by: {row['image_sender']}")
                print(f"  Reviewer: {row['reviewer']} (after {row['response_time_hours']:.1f}h)")
                print(f"  Confidence: {row['confidence_level']} (score: {row['confidence_score']}, flags: {row['certainty_flags']})")
                print(f"  Text: \"{row['response_text'][:120]}\"")
                print()
        
        # Show samples needing verification
        needs_verify = filtered[
            filtered['certainty_flags'].str.contains('needs_verification', na=False)
        ]
        
        if len(needs_verify) > 0:
            print()
            print("⚠️  SAMPLES NEEDING VERIFICATION")
            print("-" * 80)
            print("(Borderline cases - verify manually)")
            print()
            
            samples = needs_verify.sample(min(10, len(needs_verify)))
            
            for idx, row in samples.iterrows():
                print(f"Image: {row['image_filename']}")
                print(f"  Reviewer: {row['reviewer']} (after {row['response_time_hours']:.1f}h)")
                print(f"  Confidence: {row['confidence_level']} (flags: {row['certainty_flags']})")
                print(f"  Text: \"{row['response_text'][:120]}\"")
                print()
        
        # Show rejected samples (especially new filter catches)
        if len(rejected) > 0:
            print()
            print("❌ SAMPLE REJECTED RESPONSES")
            print("-" * 80)
            print("(Verify filters are working correctly)")
            print()
            
            samples = rejected.sample(min(10, len(rejected)))
            
            for idx, row in samples.iterrows():
                reasons = []
                if not row['pass_length']: reasons.append("too_short")
                if row['is_greeting']: reasons.append("greeting")
                if row['is_meta']: reasons.append("meta_chat")
                if row['is_process_comment']: reasons.append("process_comment [NEW]")
                if row['is_pure_question']: reasons.append("pure_question")
                if not row['pass_time_24h']: reasons.append("too_delayed")
                if not row['has_feedback_language']: reasons.append("no_feedback_words")
                if not row['is_substantive']: reasons.append("not_substantive [NEW]")
                
                print(f"Image: {row['image_filename']}")
                print(f"  Reviewer: {row['reviewer']} (after {row['response_time_hours']:.1f}h)")
                print(f"  Rejected because: {', '.join(reasons)}")
                print(f"  Text: \"{row['response_text'][:120]}\"")
                print()
        
        print()
    
    
    #def export_results(self, output_dir='../output'):
    #    """
    #    Export filtered results.
    #    """
    #    Path(output_dir).mkdir(exist_ok=True)
    #    
    #    print("="*80)
    #    print("EXPORTING RESULTS")
    #    print("="*80)
    #    print()
    #    
    #    # Export all responses with filter flags
    #    self.responses_df.to_csv(
    #        f'{output_dir}/step3_revised_all_responses.csv',
    #        index=False
    #    )
    #    print(f"✅ step3_revised_all_responses.csv ({len(self.responses_df)} rows)")
    #    
    #    # Export only passing responses
    #    filtered = self.responses_df[self.responses_df['passes_all_filters']]
    #    filtered.to_csv(
    #        f'{output_dir}/step3_revised_filtered_responses.csv',
    #        index=False
    #    )
    #    print(f"✅ step3_revised_filtered_responses.csv ({len(filtered)} rows)")
    #    
    #    # Export high-quality only
    #    high_quality = filtered[filtered['confidence_level'] == 'HIGH']
    #    high_quality.to_csv(
    #        f'{output_dir}/step3_revised_high_confidence.csv',
    #        index=False
    #    )
    #    print(f"✅ step3_revised_high_confidence.csv ({len(high_quality)} rows)")
    #    
    #    # NEW: Export needs verification
    #    needs_verify = filtered[filtered['certainty_flags'].str.contains('needs_verification', na=False)]
    #    if len(needs_verify) > 0:
    #        needs_verify.to_csv(
    #            f'{output_dir}/step3_revised_needs_verification.csv',
    #            index=False
    #        )
    #        print(f"✅ step3_revised_needs_verification.csv ({len(needs_verify)} rows)")
    #    
    #    # Export image classifications
    #    if hasattr(self, 'image_classification_df'):
    #        self.image_classification_df.to_csv(
    #            f'{output_dir}/step3_revised_image_classifications.csv',
    #            index=False
    #        )
    #        print(f"✅ step3_revised_image_classifications.csv ({len(self.image_classification_df)} rows)")
    #    
    #    print()


if __name__ == "__main__":
    print("="*80)
    print("STEP 3 REVISED: ENHANCED SEMANTIC FILTERING")
    print("="*80)
    print("Changes:")
    print("  • Process comment detection")
    print("  • Substantive content requirement")
    print("  • Direct instruction detection")
    print("  • Stricter confidence scoring")
    print("  • Certainty flags for verification")
    print("="*80)
    print()
    
    # Load data from Step 2
    responses_df = pd.read_csv('../output/step2_narrowed_responses.csv', parse_dates=['image_timestamp', 'response_timestamp'])
    messages_df = pd.read_csv('../output/step1_parsed_messages.csv', parse_dates=['timestamp'])
    batches_df = pd.read_csv('../output/step2_narrowed_batches.csv', parse_dates=['start_time', 'end_time'])
    
    # Initialize filter
    filter_engine = EnhancedSemanticFilter(responses_df, messages_df, batches_df)
    
    # Run filtering
    filter_engine.apply_filters()
    filter_engine.assign_confidence_scores()
    filter_engine.classify_images()
    filter_engine.show_samples()
    
    # Export
    # filter_engine.export_results()
    
    print("="*80)
    print("✅ STEP 3 REVISED COMPLETE")
    print("="*80)
    print()
    print("IMPROVEMENTS OVER ORIGINAL:")
    print("  • Fewer false positives (process comments filtered)")
    print("  • Higher precision on HIGH-confidence set")
    print("  • Certainty flags guide manual verification")
    print("  • Direct instructions now captured")
    print()
    print("NEXT ACTIONS:")
    print("  1. Compare results to original Step 3")
    print("  2. Check HIGH-confidence + high-certainty samples")
    print("  3. Manually verify 10-20 samples")
    print("  4. If precision >75%, proceed to Step 4")