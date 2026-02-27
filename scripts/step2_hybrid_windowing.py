"""
STEP 2 HYBRID: Window-Based Multi-Message Capture
Captures ALL messages within bounded discussion windows (next image OR 6h cap).
Handles batches explicitly with ordinal detection.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta


class HybridWindowAnalyzer:
    """
    Hybrid windowing approach:
    - Captures ALL messages in discussion window (not just first)
    - Window bounded by MIN(next_image, 6h)
    - Explicit batch handling with ordinal detection
    """
    
    def __init__(self, messages_df):
        self.df = messages_df.copy()
        
        # Ensure timestamp is datetime
        if not pd.api.types.is_datetime64_any_dtype(self.df['timestamp']):
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        
        # Define reviewers
        self.reviewers = ['Nikita Khanna', 'Anmol', 'rupika Moxie']
        
        # Define work posters
        image_posters = self.df[self.df['num_attachments'] > 0]['sender'].unique()
        self.work_posters = [s for s in image_posters if s not in self.reviewers]
        
        # Configuration
        self.MAX_WINDOW_HOURS = 6  # Your cap
        self.BATCH_THRESHOLD_MINUTES = 10  # Images within 10 min = batch
        self.MIN_MESSAGE_LENGTH = 10
        
        print("="*80)
        print("STEP 2 HYBRID: WINDOW-BASED MULTI-MESSAGE CAPTURE")
        print("="*80)
        print()
        print(f"Configuration:")
        print(f"  Maximum window: {self.MAX_WINDOW_HOURS} hours")
        print(f"  Batch threshold: {self.BATCH_THRESHOLD_MINUTES} minutes")
        print(f"  Min message length: {self.MIN_MESSAGE_LENGTH} chars")
        print()
        print(f"Reviewers: {', '.join(self.reviewers)}")
        print(f"Work posters: {len(self.work_posters)} people")
        print()
    
    
    def detect_batches(self):
        """
        Detect batches: multiple images from same sender within BATCH_THRESHOLD.
        Returns: DataFrame with batch info
        """
        print("="*80)
        print("STEP 1: BATCH DETECTION")
        print("="*80)
        print()
        
        # Get all work poster images
        images = self.df[
            (self.df['num_attachments'] > 0) &
            (self.df['sender'].isin(self.work_posters))
        ].sort_values('timestamp').copy()
        
        print(f"Total work poster images: {len(images)}")
        print()
        
        # Detect batches
        images['prev_sender'] = images['sender'].shift(1)
        images['prev_timestamp'] = images['timestamp'].shift(1)
        images['time_since_prev'] = (images['timestamp'] - images['prev_timestamp']).dt.total_seconds() / 60
        
        images['is_batch_continuation'] = (
            (images['sender'] == images['prev_sender']) &
            (images['time_since_prev'] <= self.BATCH_THRESHOLD_MINUTES)
        )
        
        # Assign batch IDs
        images['batch_id'] = None
        current_batch_id = 0
        
        for idx in images.index:
            if images.loc[idx, 'is_batch_continuation']:
                # Continue previous batch
                prev_idx = images.index[images.index.get_loc(idx) - 1]
                images.loc[idx, 'batch_id'] = images.loc[prev_idx, 'batch_id']
            else:
                # Check if next image starts a batch
                if idx != images.index[-1]:  # Not last image
                    next_idx = images.index[images.index.get_loc(idx) + 1]
                    if images.loc[next_idx, 'is_batch_continuation']:
                        # Start new batch
                        images.loc[idx, 'batch_id'] = f'batch_{current_batch_id}'
                        current_batch_id += 1
                    else:
                        # Singleton
                        images.loc[idx, 'batch_id'] = None
                else:
                    # Last image, singleton
                    images.loc[idx, 'batch_id'] = None
        
        # Count batches
        batches = images[images['batch_id'].notna()].groupby('batch_id').size()
        
        print("📊 BATCH STATISTICS:")
        print("-" * 80)
        print(f"Singleton images: {(images['batch_id'].isna()).sum()} ({(images['batch_id'].isna()).sum()/len(images)*100:.1f}%)")
        print(f"Images in batches: {(images['batch_id'].notna()).sum()} ({(images['batch_id'].notna()).sum()/len(images)*100:.1f}%)")
        print(f"Number of batches: {len(batches)}")
        print(f"Average batch size: {batches.mean():.1f}")
        print(f"Largest batch: {batches.max()}")
        print()
        
        # Show batch size distribution
        print("Batch size distribution:")
        batch_sizes = batches.value_counts().sort_index()
        for size, count in batch_sizes.items():
            print(f"  {int(size)} images: {count} batches")
        
        print()
        print()
        
        self.images_df = images
        return images
    
    
    def create_discussion_windows(self):
        """
        For each image/batch, create discussion window.
        Window = [image_time, MIN(next_image, image_time + 6h)]
        """
        print("="*80)
        print("STEP 2: DISCUSSION WINDOW CREATION")
        print("="*80)
        print()
        
        windows = []
        
        # Process singletons
        singletons = self.images_df[self.images_df['batch_id'].isna()].copy()
        
        for idx, img in singletons.iterrows():
            window_start = img['timestamp']
            
            # Find next image (any sender)
            future_images = self.images_df[self.images_df['timestamp'] > window_start]
            
            if len(future_images) > 0:
                next_image_time = future_images['timestamp'].min()
                window_end_natural = next_image_time
            else:
                # Last image, no natural boundary
                window_end_natural = None
            
            # Apply 6h cap
            window_end_cap = window_start + timedelta(hours=self.MAX_WINDOW_HOURS)
            
            # Take minimum
            if window_end_natural is not None:
                window_end = min(window_end_natural, window_end_cap)
                boundary_type = 'next_image' if window_end == window_end_natural else '6h_cap'
            else:
                window_end = window_end_cap
                boundary_type = '6h_cap'
            
            windows.append({
                'window_id': f'singleton_{idx}',
                'window_type': 'singleton',
                'image_line_numbers': [img['line_number']],
                'image_filenames': [img['attachment_list']],
                'image_sender': img['sender'],
                'window_start': window_start,
                'window_end': window_end,
                'window_duration_hours': (window_end - window_start).total_seconds() / 3600,
                'boundary_type': boundary_type,
                'batch_size': 1
            })
        
        # Process batches
        batches = self.images_df[self.images_df['batch_id'].notna()].groupby('batch_id')
        
        for batch_id, batch_imgs in batches:
            batch_imgs = batch_imgs.sort_values('timestamp')
            
            window_start = batch_imgs['timestamp'].min()
            
            # Find next NON-BATCH image
            future_images = self.images_df[
                (self.images_df['timestamp'] > batch_imgs['timestamp'].max()) &
                (self.images_df['batch_id'] != batch_id)
            ]
            
            if len(future_images) > 0:
                next_image_time = future_images['timestamp'].min()
                window_end_natural = next_image_time
            else:
                window_end_natural = None
            
            # Apply 6h cap
            window_end_cap = window_start + timedelta(hours=self.MAX_WINDOW_HOURS)
            
            # Take minimum
            if window_end_natural is not None:
                window_end = min(window_end_natural, window_end_cap)
                boundary_type = 'next_image' if window_end == window_end_natural else '6h_cap'
            else:
                window_end = window_end_cap
                boundary_type = '6h_cap'
            
            windows.append({
                'window_id': batch_id,
                'window_type': 'batch',
                'image_line_numbers': batch_imgs['line_number'].tolist(),
                'image_filenames': batch_imgs['attachment_list'].tolist(),
                'image_sender': batch_imgs['sender'].iloc[0],
                'window_start': window_start,
                'window_end': window_end,
                'window_duration_hours': (window_end - window_start).total_seconds() / 3600,
                'boundary_type': boundary_type,
                'batch_size': len(batch_imgs)
            })
        
        self.windows_df = pd.DataFrame(windows)
        
        # Statistics
        print("📊 WINDOW STATISTICS:")
        print("-" * 80)
        print(f"Total windows: {len(self.windows_df)}")
        print(f"  Singleton windows: {(self.windows_df['window_type'] == 'singleton').sum()}")
        print(f"  Batch windows: {(self.windows_df['window_type'] == 'batch').sum()}")
        print()
        
        print("Window duration distribution:")
        print(f"  Mean: {self.windows_df['window_duration_hours'].mean():.2f} hours")
        print(f"  Median: {self.windows_df['window_duration_hours'].median():.2f} hours")
        print(f"  Min: {self.windows_df['window_duration_hours'].min():.2f} hours")
        print(f"  Max: {self.windows_df['window_duration_hours'].max():.2f} hours")
        print()
        
        print("Boundary types:")
        boundary_dist = self.windows_df['boundary_type'].value_counts()
        for boundary, count in boundary_dist.items():
            pct = count / len(self.windows_df) * 100
            print(f"  {boundary}: {count} ({pct:.1f}%)")
        
        print()
        print()
        
        return self.windows_df
    
    
    def detect_ordinal_reference(self, text, batch_size):
        """
        Detect ordinal references in text.
        Returns: image index (0-based) if detected, else None
        """
        text_lower = text.lower()
        
        ordinal_map = {
            'first': 0, '1st': 0,
            'second': 1, '2nd': 1,
            'third': 2, '3rd': 2,
            'fourth': 3, '4th': 3,
            'fifth': 4, '5th': 4,
            'last': batch_size - 1
        }
        
        # Also check for numeric references
        number_map = {
            'one': 0, ' 1 ': 0, ' 1.': 0, ' 1)': 0,
            'two': 1, ' 2 ': 1, ' 2.': 1, ' 2)': 1,
            'three': 2, ' 3 ': 2, ' 3.': 2, ' 3)': 2,
            'four': 3, ' 4 ': 3, ' 4.': 3, ' 4)': 3,
            'five': 4, ' 5 ': 4, ' 5.': 4, ' 5)': 4,
        }
        
        all_ordinals = {**ordinal_map, **number_map}
        
        detected = []
        
        for ordinal, idx in all_ordinals.items():
            if ordinal in text_lower and idx < batch_size:
                detected.append(idx)
        
        # If multiple different ordinals detected, ambiguous
        if len(set(detected)) == 1:
            return detected[0]
        elif len(set(detected)) > 1:
            return 'multiple'  # Ambiguous
        else:
            return None
    
    
    def capture_window_messages(self):
        """
        For each window, capture ALL reviewer messages.
        Apply ordinal detection for batches.
        """
        print("="*80)
        print("STEP 3: MESSAGE CAPTURE")
        print("="*80)
        print()
        
        all_responses = []
        
        for win_idx, window in self.windows_df.iterrows():
            window_start = window['window_start']
            window_end = window['window_end']
            image_sender = window['image_sender']
            
            # Find ALL messages in window from reviewers
            messages_in_window = self.df[
                (self.df['timestamp'] >= window_start) &
                (self.df['timestamp'] < window_end) &
                (self.df['sender'].isin(self.reviewers)) &
                (self.df['text'].str.len() >= self.MIN_MESSAGE_LENGTH) &
                (self.df['sender'] != image_sender)  # No self-replies
            ].copy()
            
            # For each message, determine attribution
            for msg_idx, msg in messages_in_window.iterrows():
                response_time_hours = (msg['timestamp'] - window_start).total_seconds() / 3600
                
                # Base response record
                response_record = {
                    'window_id': window['window_id'],
                    'window_type': window['window_type'],
                    'batch_size': window['batch_size'],
                    'image_sender': image_sender,
                    'response_line_number': msg['line_number'],
                    'response_timestamp': msg['timestamp'],
                    'response_sender': msg['sender'],
                    'response_text': msg['text'],
                    'response_time_hours': response_time_hours,
                    'window_duration_hours': window['window_duration_hours'],
                    'boundary_type': window['boundary_type']
                }
                
                if window['window_type'] == 'singleton':
                    # Simple case: one image
                    response_record['image_line_number'] = window['image_line_numbers'][0]
                    response_record['image_filename'] = window['image_filenames'][0]
                    response_record['ordinal_detected'] = None
                    response_record['disambiguation_confidence'] = 'high'
                    response_record['attributed_to'] = 'singleton'
                    
                    all_responses.append(response_record)
                
                else:
                    # Batch: try ordinal detection
                    ordinal_idx = self.detect_ordinal_reference(msg['text'], window['batch_size'])
                    
                    if ordinal_idx is not None and ordinal_idx != 'multiple':
                        # Clear ordinal detected
                        response_record['image_line_number'] = window['image_line_numbers'][ordinal_idx]
                        response_record['image_filename'] = window['image_filenames'][ordinal_idx]
                        response_record['ordinal_detected'] = ordinal_idx
                        response_record['disambiguation_confidence'] = 'high'
                        response_record['attributed_to'] = f'image_{ordinal_idx}'
                        
                        all_responses.append(response_record)
                    
                    elif ordinal_idx == 'multiple':
                        # Multiple ordinals (ambiguous)
                        response_record['image_line_number'] = None
                        response_record['image_filename'] = None
                        response_record['ordinal_detected'] = 'multiple'
                        response_record['disambiguation_confidence'] = 'ambiguous'
                        response_record['attributed_to'] = 'batch_ambiguous'
                        
                        all_responses.append(response_record)
                    
                    else:
                        # No ordinal (ambiguous, but keep as batch-level)
                        response_record['image_line_number'] = None
                        response_record['image_filename'] = None
                        response_record['ordinal_detected'] = None
                        response_record['disambiguation_confidence'] = 'low'
                        response_record['attributed_to'] = 'batch_ambiguous'
                        
                        all_responses.append(response_record)
        
        self.responses_df = pd.DataFrame(all_responses)
        
        # Statistics
        print("📊 MESSAGE CAPTURE STATISTICS:")
        print("-" * 80)
        print(f"Total captured responses: {len(self.responses_df)}")
        print()
        
        print("By reviewer:")
        reviewer_dist = self.responses_df['response_sender'].value_counts()
        for reviewer in self.reviewers:
            count = reviewer_dist.get(reviewer, 0)
            pct = count / len(self.responses_df) * 100 if len(self.responses_df) > 0 else 0
            print(f"  {reviewer}: {count} ({pct:.1f}%)")
        print()
        
        print("By window type:")
        window_type_dist = self.responses_df['window_type'].value_counts()
        for wtype, count in window_type_dist.items():
            pct = count / len(self.responses_df) * 100
            print(f"  {wtype}: {count} ({pct:.1f}%)")
        print()
        
        print("Disambiguation confidence:")
        confidence_dist = self.responses_df['disambiguation_confidence'].value_counts()
        for conf, count in confidence_dist.items():
            pct = count / len(self.responses_df) * 100
            print(f"  {conf}: {count} ({pct:.1f}%)")
        print()
        
        print("Response time distribution:")
        print(f"  Mean: {self.responses_df['response_time_hours'].mean():.2f} hours")
        print(f"  Median: {self.responses_df['response_time_hours'].median():.2f} hours")
        print(f"  Within 1h: {(self.responses_df['response_time_hours'] <= 1).sum()} ({(self.responses_df['response_time_hours'] <= 1).sum()/len(self.responses_df)*100:.1f}%)")
        print(f"  Within 3h: {(self.responses_df['response_time_hours'] <= 3).sum()} ({(self.responses_df['response_time_hours'] <= 3).sum()/len(self.responses_df)*100:.1f}%)")
        print(f"  Within 6h: {(self.responses_df['response_time_hours'] <= 6).sum()} ({(self.responses_df['response_time_hours'] <= 6).sum()/len(self.responses_df)*100:.1f}%)")
        print()
        
        # Ordinal detection success rate
        batch_responses = self.responses_df[self.responses_df['window_type'] == 'batch']
        if len(batch_responses) > 0:
            ordinal_success = batch_responses['ordinal_detected'].notna().sum()
            print(f"Ordinal detection for batches:")
            print(f"  Total batch responses: {len(batch_responses)}")
            print(f"  Ordinal detected: {ordinal_success} ({ordinal_success/len(batch_responses)*100:.1f}%)")
            print(f"  Ambiguous (no ordinal): {(batch_responses['ordinal_detected'].isna()).sum()} ({(batch_responses['ordinal_detected'].isna()).sum()/len(batch_responses)*100:.1f}%)")
        
        print()
        print()
        
        return self.responses_df
    
    
    def show_samples(self):
        """
        Show sample captures for verification.
        """
        print("="*80)
        print("STEP 4: SAMPLE VERIFICATION")
        print("="*80)
        print()
        
        # Sample singleton responses
        singleton_responses = self.responses_df[
            self.responses_df['window_type'] == 'singleton'
        ]
        
        if len(singleton_responses) > 0:
            print("📝 SAMPLE SINGLETON RESPONSES:")
            print("-" * 80)
            
            samples = singleton_responses.sample(min(5, len(singleton_responses)))
            
            for idx, resp in samples.iterrows():
                print(f"Image: {resp['image_filename']}")
                print(f"  Window: {resp['window_duration_hours']:.1f}h ({resp['boundary_type']})")
                print(f"  Reviewer: {resp['response_sender']} (after {resp['response_time_hours']:.1f}h)")
                print(f"  Text: \"{resp['response_text'][:100]}\"")
                print()
        
        # Sample batch responses with ordinal
        batch_ordinal = self.responses_df[
            (self.responses_df['window_type'] == 'batch') &
            (self.responses_df['ordinal_detected'].notna()) &
            (self.responses_df['ordinal_detected'] != 'multiple')
        ]
        
        if len(batch_ordinal) > 0:
            print()
            print("📝 SAMPLE BATCH RESPONSES (Ordinal Detected):")
            print("-" * 80)
            
            samples = batch_ordinal.sample(min(5, len(batch_ordinal)))
            
            for idx, resp in samples.iterrows():
                print(f"Batch: {resp['window_id']} (size {resp['batch_size']})")
                print(f"  Attributed to: Image #{resp['ordinal_detected']} → {resp['image_filename']}")
                print(f"  Reviewer: {resp['response_sender']} (after {resp['response_time_hours']:.1f}h)")
                print(f"  Text: \"{resp['response_text'][:100]}\"")
                print()
        
        # Sample ambiguous batch responses
        batch_ambiguous = self.responses_df[
            (self.responses_df['window_type'] == 'batch') &
            (self.responses_df['disambiguation_confidence'] == 'low')
        ]
        
        if len(batch_ambiguous) > 0:
            print()
            print("⚠️  SAMPLE AMBIGUOUS BATCH RESPONSES:")
            print("-" * 80)
            
            samples = batch_ambiguous.sample(min(5, len(batch_ambiguous)))
            
            for idx, resp in samples.iterrows():
                print(f"Batch: {resp['window_id']} (size {resp['batch_size']})")
                print(f"  Attribution: AMBIGUOUS (no ordinal detected)")
                print(f"  Reviewer: {resp['response_sender']} (after {resp['response_time_hours']:.1f}h)")
                print(f"  Text: \"{resp['response_text'][:100]}\"")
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
    #    # Export windows
    #    self.windows_df.to_csv(
    #        f'{output_dir}/step2_hybrid_windows.csv',
    #        index=False
    #    )
    #    print(f"✅ step2_hybrid_windows.csv ({len(self.windows_df)} rows)")
    #    
    #    # Export all responses
    #    self.responses_df.to_csv(
    #        f'{output_dir}/step2_hybrid_responses.csv',
    #        index=False
    #    )
    #    print(f"✅ step2_hybrid_responses.csv ({len(self.responses_df)} rows)")
    #    
    #    # Export high-confidence only (singleton + batch with ordinal)
    #    high_confidence = self.responses_df[
    #        self.responses_df['disambiguation_confidence'] == 'high'
    #    ]
    #    high_confidence.to_csv(
    #        f'{output_dir}/step2_hybrid_high_confidence.csv',
    #        index=False
    #    )
    #    print(f"✅ step2_hybrid_high_confidence.csv ({len(high_confidence)} rows)")
    #    
    #    # Export batch ambiguous for review
    #    batch_ambiguous = self.responses_df[
    #        (self.responses_df['window_type'] == 'batch') &
    #        (self.responses_df['disambiguation_confidence'].isin(['low', 'ambiguous']))
    #    ]
    #    if len(batch_ambiguous) > 0:
    #        batch_ambiguous.to_csv(
    #            f'{output_dir}/step2_hybrid_batch_ambiguous.csv',
    #            index=False
    #        )
    #        print(f"✅ step2_hybrid_batch_ambiguous.csv ({len(batch_ambiguous)} rows)")
    #    
    #    # Export images with metadata
    #    self.images_df.to_csv(
    #        f'{output_dir}/step2_hybrid_images.csv',
    #        index=False
    #    )
    #    print(f"✅ step2_hybrid_images.csv ({len(self.images_df)} rows)")
    #    
    #    print()

if __name__ == "__main__":
    # Load Step 1 data
    messages_df = pd.read_csv('../output/step1_parsed_messages.csv', parse_dates=['timestamp'])
    
    # Initialize analyzer
    analyzer = HybridWindowAnalyzer(messages_df)
    
    # Run analysis
    analyzer.detect_batches()
    analyzer.create_discussion_windows()
    analyzer.capture_window_messages()
    analyzer.show_samples()
    
    # Export
    # analyzer.export_results()
    
    print("="*80)
    print("✅ STEP 2 HYBRID COMPLETE")
    print("="*80)
    print()
    print("KEY METRICS:")
    print(f"  Total responses captured: {len(analyzer.responses_df)}")
    print(f"  High-confidence responses: {(analyzer.responses_df['disambiguation_confidence'] == 'high').sum()}")
    print(f"  Ambiguous batch responses: {(analyzer.responses_df['disambiguation_confidence'].isin(['low', 'ambiguous'])).sum()}")
    print()
    print("NEXT STEPS:")
    print("  1. Review samples above")
    print("  2. Check step2_hybrid_high_confidence.csv")
    print("  3. Review step2_hybrid_batch_ambiguous.csv (manual annotation candidates)")
    print("  4. Proceed to Step 3 (content filtering)")