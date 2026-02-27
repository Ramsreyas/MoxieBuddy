"""
STEP 3: Enhanced Content Filtering for Hybrid Responses
Applies comprehensive filters to identify real feedback.
Works with Step 2 hybrid output.
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path


class EnhancedContentFilter:
    """
    Multi-stage content filtering with comprehensive vocabulary.
    Designed for Step 2 hybrid responses.
    """
    
    def __init__(self, responses_df):
        self.responses_df = responses_df.copy()
        
        print("="*80)
        print("STEP 3: ENHANCED CONTENT FILTERING")
        print("="*80)
        print()
        print(f"Loaded {len(self.responses_df)} responses from Step 2")
        print()
        
        # Initialize vocabularies
        self._init_vocabularies()
    
    
    def _init_vocabularies(self):
        """
        Initialize comprehensive feedback vocabularies.
        """
        # === QUALITY DESCRIPTORS ===
        self.quality_positive = [
            'good', 'great', 'excellent', 'perfect', 'amazing', 'fantastic',
            'beautiful', 'lovely', 'nice', 'clean', 'clear', 'sharp',
            'strong', 'powerful', 'effective', 'compelling', 'engaging',
            'polished', 'refined', 'elegant', 'sophisticated', 'professional',
            'crisp', 'sleek', 'modern', 'fresh', 'vibrant', 'dynamic',
            'better', 'best', 'improved', 'superior', 'works', 'working'
        ]
        
        self.quality_negative = [
            'bad', 'poor', 'terrible', 'awful', 'horrible', 'weak',
            'unclear', 'confusing', 'messy', 'cluttered', 'busy',
            'flat', 'dull', 'boring', 'bland', 'generic', 'stale',
            'outdated', 'old', 'cheap', 'tacky', 'unprofessional',
            'rough', 'clunky', 'awkward', 'off', 'weird', 'strange',
            'worse', 'worst', 'lacking', 'missing', 'incomplete'
        ]
        
        # === EMOTIONAL/GUT REACTIONS ===
        self.emotional_reactions = [
            'love', 'like', 'hate', 'dislike', 'prefer',
            'feels', 'feeling', 'felt', 'vibe', 'vibes',
            'energy', 'mood', 'tone', 'sense', 'impression',
            'edgy', 'punchy', 'bold', 'safe', 'risky'
        ]
        
        # === COMPARATIVE LANGUAGE ===
        self.comparative = [
            'better', 'worse', 'best', 'worst',
            'more', 'less', 'too', 'very', 'quite', 'really',
            'much', 'way', 'far', 'bit', 'little', 'lot',
            'rather', 'instead', 'compared', 'than'
        ]
        
        # === DIRECTIVE LANGUAGE ===
        self.directives = [
            'needs', 'need', 'must', 'should', 'has to', 'have to',
            'got to', 'gotta', 'ought to', 'supposed to',
            'required', 'necessary', 'essential', 'important'
        ]
        
        # === ACTION VERBS ===
        self.action_verbs = [
            'fix', 'change', 'modify', 'update', 'revise', 'edit',
            'remove', 'delete', 'cut', 'trim', 'reduce',
            'add', 'include', 'insert', 'put', 'place',
            'make', 'create', 'build', 'develop',
            'improve', 'enhance', 'boost', 'strengthen',
            'adjust', 'tweak', 'refine', 'polish',
            'simplify', 'clarify', 'clean', 'streamline',
            'try', 'test', 'experiment', 'explore',
            'use', 'apply', 'implement', 'incorporate',
            'replace', 'swap', 'switch', 'shift'
        ]
        
        # === NEGATION & PROBLEMS ===
        self.negation_problems = [
            'not', "don't", "doesn't", "didn't", "won't", "can't", "shouldn't",
            "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't",
            'no', 'never', 'none', 'nothing', 'nowhere',
            'issue', 'problem', 'concern', 'worry', 'trouble',
            'wrong', 'incorrect', 'error', 'mistake', 'flaw',
            'missing', 'lacking', 'absent', 'incomplete', 'unfinished'
        ]
        
        # === BRAND/STYLE LANGUAGE ===
        self.brand_style = [
            'brand', 'branded', 'branding', 'on brand', 'off brand', 'brand-y', 'brandy',
            'style', 'styled', 'styling', 'aesthetic', 'look', 'visual',
            'identity', 'voice', 'tone', 'personality',
            'apple', 'google', 'nike', 'minimal', 'minimalist', 'luxury',
            'premium', 'authentic', 'genuine', 'consistent', 'inconsistent'
        ]
        
        # === SIZE/SCALE LANGUAGE ===
        self.size_scale = [
            'big', 'bigger', 'biggest', 'large', 'larger', 'huge',
            'small', 'smaller', 'smallest', 'tiny', 'little',
            'long', 'longer', 'short', 'shorter',
            'wide', 'wider', 'narrow', 'narrower',
            'thick', 'thicker', 'thin', 'thinner'
        ]
        
        # === VISIBILITY/READABILITY ===
        self.visibility = [
            'visible', 'invisible', 'hidden', 'clear', 'unclear',
            'readable', 'unreadable', 'legible', 'illegible',
            'see', 'seen', 'show', 'shown', 'hide', 'hidden',
            'stand out', 'stands out', 'pop', 'pops', 'blend', 'blends',
            'contrast', 'bright', 'dark', 'light', 'dim'
        ]
        
        # === EFFECTIVENESS LANGUAGE ===
        self.effectiveness = [
            'works', 'working', "doesn't work", 'effective', 'ineffective',
            'convincing', 'unconvincing', 'compelling', 'uncompelling',
            'impactful', 'powerful', 'punchy', 'weak',
            'hits', 'misses', 'lands', "doesn't land",
            'resonates', 'connects', 'clicks', 'makes sense'
        ]
        
        # === COMPARISON ===
        self.competitor_refs = [
            'like', 'similar to', 'reminds me of', 'looks like',
            'compared to', 'vs', 'versus', 'than',
            'competitors', 'competition', 'market', 'industry'
        ]
        
        # === INFORMAL/CASUAL FEEDBACK ===
        self.informal = [
            'feels', 'feel', 'felt', 'vibe', 'vibes', 'energy',
            'kinda', 'sorta', 'pretty', 'quite', 'really',
            'way', 'super', 'very', 'too', 'so',
            'honestly', 'personally', 'to me', 'i think'
        ]
        
        # === SUGGESTIONS ===
        self.suggestions = [
            'suggest', 'recommend', 'propose', 'advise',
            'how about', 'what if', 'what about', 'why not',
            'instead', 'rather', 'alternatively', 'or',
            'try', 'test', 'explore', 'consider', 'maybe',
            'could', 'would', 'should', 'might'
        ]
        
        # === APPROVAL/REJECTION ===
        self.approval_rejection = [
            'approved', 'approve', 'yes', 'go', 'ship', 'publish',
            'reject', 'rejected', 'no', 'nope', 'stop', "don't use",
            'pass', 'fail', 'accept', 'decline', 'finalize', 'final'
        ]
        
        # === DIRECT INSTRUCTIONS ===
        self.instructions = [
            'has to say', 'have to say', 'has to include', 'have to include',
            'must say', 'must include', 'must show', 'must have',
            'needs to say', 'needs to include', 'needs to show',
            'should say', 'should include', 'should show'
        ]
        
        # Combine all feedback words
        self.all_feedback_words = (
            self.quality_positive + self.quality_negative +
            self.emotional_reactions + self.comparative +
            self.directives + self.action_verbs +
            self.negation_problems + self.brand_style +
            self.size_scale + self.visibility +
            self.effectiveness + self.competitor_refs +
            self.informal + self.suggestions +
            self.approval_rejection
        )
        
        # Strong feedback words (for substantive content check)
        self.strong_feedback = (
            self.directives + self.action_verbs +
            self.quality_negative + self.negation_problems +
            ['good', 'great', 'excellent', 'perfect', 'love', 'hate', 'approved', 'rejected']
        )
        
        # === NOISE PATTERNS ===
        self.greetings = [
            'good morning', 'good night', 'good evening', 'hello', 'hi everyone',
            'hey everyone', 'gm ', 'gn ', ' gm', ' gn', 'morning everyone'
        ]
        
        self.meta_chat = [
            'when is the deadline', 'what time is the meeting', 'who is joining',
            'where is the file', 'when are we meeting', 'what time should we',
            'deadline', 'meeting today', 'zoom link', 'call in'
        ]
        
        self.process_comments = [
            "we don't need", "don't need to", "don't need", 
            "pls don't", "please don't", "plz don't",
            "shouldn't discuss", "don't discuss", "pls discuss",
            "if everyone is colocated", "if everyone is co-located",
            "when everyone is", "since everyone is"
        ]
        
        self.personal_status = [
            "i'm free", "i am free", "im free",
            "i'm available", "i am available",
            "i'm here", "i am here",
            "i'm out", "i am out", "im out",
            "i'm busy", "i am busy",
            "reaching office", "reached office", "in office",
            "on my way", "running late", "be there"
        ]
        
        print("✅ Initialized comprehensive vocabulary")
        print(f"   Total feedback words: {len(self.all_feedback_words)}")
        print(f"   Strong feedback words: {len(self.strong_feedback)}")
        print()
    
    
    def apply_filters(self):
        """
        Apply all content filters.
        """
        print("="*80)
        print("STAGE 1: CONTENT FILTERING")
        print("="*80)
        print()
        
        # Create lowercase text for matching
        self.responses_df['text_lower'] = self.responses_df['response_text'].str.lower()
        
        # Filter 1: Length (should already be 10+ from Step 2, but verify)
        self.responses_df['pass_length'] = self.responses_df['response_text'].str.len() >= 10
        
        # Filter 2: Not a greeting
        self.responses_df['is_greeting'] = self.responses_df['text_lower'].apply(
            lambda x: any(greet in x for greet in self.greetings)
        )
        self.responses_df['pass_greeting'] = ~self.responses_df['is_greeting']
        
        # Filter 3: Not meta-chat (with context awareness)
        self.responses_df['is_meta'] = self.responses_df['text_lower'].apply(
            self._is_meta_chat_robust
        )
        self.responses_df['pass_meta'] = ~self.responses_df['is_meta']
        
        # Filter 4: Not process comment
        self.responses_df['is_process_comment'] = self.responses_df['text_lower'].apply(
            lambda x: any(proc in x for proc in self.process_comments)
        )
        self.responses_df['pass_process'] = ~self.responses_df['is_process_comment']
        
        # Filter 5: Not personal status
        self.responses_df['is_personal_status'] = self.responses_df['text_lower'].apply(
            lambda x: any(status in x for status in self.personal_status) and len(x) < 50
        )
        self.responses_df['pass_status'] = ~self.responses_df['is_personal_status']
        
        # Filter 6: Has feedback language
        self.responses_df['has_feedback_language'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.all_feedback_words)
        )
        
        # Filter 7: Has instruction patterns
        self.responses_df['is_instruction'] = self.responses_df['text_lower'].apply(
            lambda x: any(instr in x for instr in self.instructions)
        )
        
        # Combined feedback flag
        self.responses_df['has_feedback'] = (
            self.responses_df['has_feedback_language'] |
            self.responses_df['is_instruction']
        )
        
        # Filter 8: Not pure question (ends with ? but no feedback)
        self.responses_df['is_pure_question'] = (
            self.responses_df['response_text'].str.endswith('?') &
            ~self.responses_df['has_feedback']
        )
        self.responses_df['pass_question'] = ~self.responses_df['is_pure_question']
        
        # Filter 9: Substantive content
        self.responses_df['has_strong_feedback'] = self.responses_df['text_lower'].apply(
            lambda x: any(word in x for word in self.strong_feedback)
        )
        
        self.responses_df['is_substantive'] = (
            (self.responses_df['response_text'].str.len() >= 20) |
            self.responses_df['has_strong_feedback'] |
            self.responses_df['is_instruction']
        )
        
        # COMBINED: Pass ALL filters
        self.responses_df['passes_all_filters'] = (
            self.responses_df['pass_length'] &
            self.responses_df['pass_greeting'] &
            self.responses_df['pass_meta'] &
            self.responses_df['pass_process'] &
            self.responses_df['pass_status'] &
            self.responses_df['pass_question'] &
            self.responses_df['has_feedback'] &
            self.responses_df['is_substantive']
        )
        
        # Report results
        total = len(self.responses_df)
        
        print("📊 FILTER RESULTS:")
        print("-" * 80)
        print(f"Total responses: {total}")
        print()
        print("Filter cascade:")
        print(f"  ✓ Pass length (≥10 chars):     {self.responses_df['pass_length'].sum():4d} ({self.responses_df['pass_length'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass greeting filter:        {self.responses_df['pass_greeting'].sum():4d} ({self.responses_df['pass_greeting'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass meta-chat filter:       {self.responses_df['pass_meta'].sum():4d} ({self.responses_df['pass_meta'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass process filter:         {self.responses_df['pass_process'].sum():4d} ({self.responses_df['pass_process'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass status filter:          {self.responses_df['pass_status'].sum():4d} ({self.responses_df['pass_status'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Pass question filter:        {self.responses_df['pass_question'].sum():4d} ({self.responses_df['pass_question'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Has feedback language:       {self.responses_df['has_feedback'].sum():4d} ({self.responses_df['has_feedback'].sum()/total*100:5.1f}%)")
        print(f"  ✓ Is substantive:              {self.responses_df['is_substantive'].sum():4d} ({self.responses_df['is_substantive'].sum()/total*100:5.1f}%)")
        print()
        print(f"✅ PASS ALL FILTERS: {self.responses_df['passes_all_filters'].sum():4d} ({self.responses_df['passes_all_filters'].sum()/total*100:5.1f}%)")
        print(f"❌ REJECTED: {(~self.responses_df['passes_all_filters']).sum():4d} ({(~self.responses_df['passes_all_filters']).sum()/total*100:5.1f}%)")
        
        print()
        print()
    
    
    def _is_meta_chat_robust(self, text):
        """
        Robust meta-chat detection with context awareness.
        """
        # Short messages with only logistics words
        logistics_words = ['deadline', 'meeting', 'zoom', 'call']
        
        if len(text) < 50:
            word_count = sum(1 for word in logistics_words if word in text)
            total_words = len(text.split())
            if word_count / max(total_words, 1) > 0.5:
                return True
        
        # Pure meta patterns at start
        meta_starts = ['when is', 'what time', 'who is', 'where is']
        for pattern in meta_starts:
            if text.startswith(pattern):
                # Check if has feedback content after
                feedback_present = any(word in text for word in self.all_feedback_words[:50])
                if not feedback_present:
                    return True
        
        return False
    
    
    def assign_confidence_scores(self):
        """
        Assign confidence scores to filtered responses.
        Preserves Step 2 disambiguation confidence.
        """
        print("="*80)
        print("STAGE 2: CONFIDENCE SCORING")
        print("="*80)
        print()
        
        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()
        
        def calculate_content_confidence(row):
            score = 0
            reasons = []
            
            # Time-based (max 3 points)
            if row['response_time_hours'] <= 1:
                score += 3
                reasons.append("within_1h")
            elif row['response_time_hours'] <= 3:
                score += 2
                reasons.append("within_3h")
            else:
                score += 1
                reasons.append("within_6h")
            
            # Step 2 disambiguation (max 3 points)
            if row['disambiguation_confidence'] == 'high':
                score += 3
                reasons.append("clear_attribution")
            elif row['disambiguation_confidence'] == 'medium':
                score += 1
                reasons.append("medium_attribution")
            # low/ambiguous = 0 points
            
            # Feedback strength (max 2 points)
            if row['has_strong_feedback']:
                score += 2
                reasons.append("strong_feedback")
            elif row['has_feedback_language']:
                score += 1
                reasons.append("feedback_present")
            
            # Classify
            if score >= 6:
                confidence = "HIGH"
            elif score >= 4:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"
            
            return pd.Series({
                'content_confidence_score': score,
                'content_confidence_level': confidence,
                'confidence_reasons': ', '.join(reasons)
            })
        
        confidence_data = filtered.apply(calculate_content_confidence, axis=1)
        filtered = pd.concat([filtered, confidence_data], axis=1)
        
        # Update main dataframe
        for col in ['content_confidence_score', 'content_confidence_level', 'confidence_reasons']:
            self.responses_df[col] = None
        
        self.responses_df.loc[filtered.index, 'content_confidence_score'] = filtered['content_confidence_score']
        self.responses_df.loc[filtered.index, 'content_confidence_level'] = filtered['content_confidence_level']
        self.responses_df.loc[filtered.index, 'confidence_reasons'] = filtered['confidence_reasons']
        
        # Report
        print("📊 CONFIDENCE DISTRIBUTION:")
        print("-" * 80)
        
        conf_dist = filtered['content_confidence_level'].value_counts()
        total_filtered = len(filtered)
        
        for level in ['HIGH', 'MEDIUM', 'LOW']:
            count = conf_dist.get(level, 0)
            pct = (count / total_filtered * 100) if total_filtered > 0 else 0
            print(f"  {level:8s}: {count:4d} ({pct:5.1f}%)")
        
        print()
        print()
    
    
    def classify_images(self):
        """
        Classify images based on filtered responses.
        """
        print("="*80)
        print("STAGE 3: IMAGE CLASSIFICATION")
        print("="*80)
        print()
        
        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()
        
        # Get unique images (use window_id as some batches don't have single image attribution)
        all_windows = self.responses_df['window_id'].unique()
        
        image_classifications = []
        
        for window_id in all_windows:
            window_responses = filtered[filtered['window_id'] == window_id]
            
            if len(window_responses) == 0:
                classification = "NO_LINKAGE"
                best_confidence = None
                num_responses = 0
            else:
                num_responses = len(window_responses)
                
                # Get best confidence
                if (window_responses['content_confidence_level'] == 'HIGH').any():
                    classification = "HIGH_QUALITY"
                    best_confidence = "HIGH"
                elif (window_responses['content_confidence_level'] == 'MEDIUM').any():
                    classification = "MEDIUM_QUALITY"
                    best_confidence = "MEDIUM"
                else:
                    classification = "LOW_QUALITY"
                    best_confidence = "LOW"
            
            # Get window info
            window_info = self.responses_df[self.responses_df['window_id'] == window_id].iloc[0]
            
            image_classifications.append({
                'window_id': window_id,
                'window_type': window_info['window_type'],
                'batch_size': window_info['batch_size'],
                'image_sender': window_info['image_sender'],
                'classification': classification,
                'best_confidence': best_confidence,
                'num_filtered_responses': num_responses
            })
        
        self.image_classification_df = pd.DataFrame(image_classifications)
        
        # Report
        print("📊 IMAGE/WINDOW CLASSIFICATION:")
        print("-" * 80)
        
        total = len(self.image_classification_df)
        class_dist = self.image_classification_df['classification'].value_counts()
        
        for cls in ['HIGH_QUALITY', 'MEDIUM_QUALITY', 'LOW_QUALITY', 'NO_LINKAGE']:
            count = class_dist.get(cls, 0)
            pct = (count / total * 100) if total > 0 else 0
            print(f"  {cls:15s}: {count:4d} ({pct:5.1f}%)")
        
        usable = class_dist.get('HIGH_QUALITY', 0) + class_dist.get('MEDIUM_QUALITY', 0)
        print()
        print(f"Total usable (HIGH + MEDIUM): {usable:4d} ({usable/total*100:5.1f}%)")
        
        print()
        print()
    
    
    def show_samples(self):
        """
        Show samples for verification.
        """
        print("="*80)
        print("STAGE 4: SAMPLE VERIFICATION")
        print("="*80)
        print()
        
        filtered = self.responses_df[self.responses_df['passes_all_filters']].copy()
        rejected = self.responses_df[~self.responses_df['passes_all_filters']].copy()
        
        # HIGH confidence samples
        high_conf = filtered[filtered['content_confidence_level'] == 'HIGH']
        
        if len(high_conf) > 0:
            print("✅ SAMPLE HIGH-CONFIDENCE RESPONSES:")
            print("-" * 80)
            
            samples = high_conf.sample(min(10, len(high_conf)))
            
            for idx, row in samples.iterrows():
                print(f"Window: {row['window_id']} ({row['window_type']})")
                print(f"  Reviewer: {row['response_sender']} (after {row['response_time_hours']:.1f}h)")
                print(f"  Confidence: {row['content_confidence_level']} (score: {row['content_confidence_score']})")
                print(f"  Text: \"{row['response_text'][:100]}\"")
                print()
        
        # Rejected samples
        if len(rejected) > 0:
            print()
            print("❌ SAMPLE REJECTED RESPONSES:")
            print("-" * 80)
            
            samples = rejected.sample(min(10, len(rejected)))
            
            for idx, row in samples.iterrows():
                reasons = []
                if not row['pass_greeting']: reasons.append("greeting")
                if not row['pass_meta']: reasons.append("meta_chat")
                if not row['pass_process']: reasons.append("process_comment")
                if not row['pass_status']: reasons.append("personal_status")
                if not row['pass_question']: reasons.append("pure_question")
                if not row['has_feedback']: reasons.append("no_feedback")
                if not row['is_substantive']: reasons.append("not_substantive")
                
                print(f"Window: {row['window_id']}")
                print(f"  Rejected: {', '.join(reasons)}")
                print(f"  Text: \"{row['response_text'][:100]}\"")
                print()
        
        print()
    
    
    #def export_results(self, output_dir='../output'):
    #    """
    #    Export all results.
    #    """
    #    Path(output_dir).mkdir(exist_ok=True)
    #    
    #    print("="*80)
    #    print("EXPORTING RESULTS")
    #    print("="*80)
    #    print()
    #    
    #    # All responses with flags
    #    self.responses_df.to_csv(
    #        f'{output_dir}/step3_all_responses_filtered.csv',
    #        index=False
    #    )
    #    print(f"✅ step3_all_responses_filtered.csv ({len(self.responses_df)} rows)")
    #    
    #    # Filtered only
    #    filtered = self.responses_df[self.responses_df['passes_all_filters']]
    #    filtered.to_csv(
    #        f'{output_dir}/step3_filtered_responses.csv',
    #        index=False
    #    )
    #    print(f"✅ step3_filtered_responses.csv ({len(filtered)} rows)")
    #    
    #    # High confidence only
    #    high_conf = filtered[filtered['content_confidence_level'] == 'HIGH']
    #    high_conf.to_csv(
    #        f'{output_dir}/step3_high_confidence.csv',
    #        index=False
    #    )
    #    print(f"✅ step3_high_confidence.csv ({len(high_conf)} rows)")
    #    
    #    # Batch ambiguous (for manual annotation)
    #    batch_ambiguous = filtered[
    #        (filtered['window_type'] == 'batch') &
    #        (filtered['disambiguation_confidence'].isin(['low', 'ambiguous']))
    #    ]
    #    if len(batch_ambiguous) > 0:
    #        batch_ambiguous.to_csv(
    #            f'{output_dir}/step3_batch_ambiguous_for_annotation.csv',
    #            index=False
    #        )
    #        print(f"✅ step3_batch_ambiguous_for_annotation.csv ({len(batch_ambiguous)} rows) [MANUAL ANNOTATION]")
    #    
    #    # Image classifications
    #    self.image_classification_df.to_csv(
    #        f'{output_dir}/step3_image_classifications.csv',
    #        index=False
    #    )
    #    print(f"✅ step3_image_classifications.csv ({len(self.image_classification_df)} rows)")
    #    
    #    print()


if __name__ == "__main__":
    # Load Step 2 hybrid output
    responses_df = pd.read_csv('../output/step2_hybrid_responses.csv', parse_dates=['response_timestamp'])
    
    # Initialize filter
    content_filter = EnhancedContentFilter(responses_df)
    
    # Run filtering
    content_filter.apply_filters()
    content_filter.assign_confidence_scores()
    content_filter.classify_images()
    content_filter.show_samples()
    
    # Export
    # content_filter.export_results()
    
    print("="*80)
    print("✅ STEP 3 COMPLETE")
    print("="*80)
    print()
    print("NEXT STEPS:")
    print("  1. Review samples above")
    print("  2. Check step3_high_confidence.csv")
    print("  3. Open step3_batch_ambiguous_for_annotation.csv")
    print("  4. Manually annotate ambiguous batches")
    print("  5. Proceed with analysis on clean dataset")