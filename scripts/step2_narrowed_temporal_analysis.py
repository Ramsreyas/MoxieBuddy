"""
STEP 2: Narrowed Temporal Analysis (Revised)
Focus on 3 primary reviewers with aggressive filtering and diagnostics.
"""

import pandas as pd
import numpy as np
from datetime import timedelta
from pathlib import Path


class NarrowedReviewerAnalyzer:
    """
    Focused analysis on primary reviewers with quality controls.
    """
    
    def __init__(self, messages_df):
        self.df = messages_df.copy()
        
        # REDUCED REVIEWER SET - Only active, fast responders
        self.feedback_givers = [
            'Nikita Khanna',
            'Anmol',
            'rupika Moxie'
        ]
        
        # Identify work posters
        image_posters = self.df[self.df['num_attachments'] > 0]['sender'].unique()
        self.work_posters = [s for s in image_posters if s not in self.feedback_givers]
        
        # Add helper columns
        self.df['is_feedback_giver'] = self.df['sender'].isin(self.feedback_givers)
        self.df['is_work_poster'] = self.df['sender'].isin(self.work_posters)
        self.df['has_image'] = self.df['num_attachments'] > 0
        self.df['text_length'] = self.df['text'].str.len()
        
        # Sort by timestamp
        self.df = self.df.sort_values('timestamp').reset_index(drop=True)
        
        print(f"✅ Initialized with {len(self.feedback_givers)} reviewers")
        print(f"✅ Identified {len(self.work_posters)} work posters")
        print()
    
    
    def analyze_with_time_windows(self):
        """
        Analyze response patterns using multiple time windows.
        Shows coverage and quality at different window sizes.
        """
        print("="*80)
        print("STEP 2A: TIME WINDOW COVERAGE ANALYSIS")
        print("="*80)
        print()
        
        # Get images from work posters
        image_messages = self.df[
            (self.df['has_image']) & 
            (self.df['is_work_poster'])
        ].copy()
        
        print(f"📊 Analyzing {len(image_messages)} images posted by work posters")
        print()
        
        # Define multiple time windows to test (in hours)
        time_windows = [3, 6, 12, 24, 48, 72]
        
        # Store all response data
        all_responses = []
        
        for idx, image_row in image_messages.iterrows():
            image_time = image_row['timestamp']
            image_sender = image_row['sender']
            
            # Find all messages after this image
            future_messages = self.df[
                (self.df['timestamp'] > image_time) &
                (self.df['sender'] != image_sender) &  # Exclude self-replies
                (self.df['is_feedback_giver']) &  # Only from reviewers
                (self.df['text_length'] >= 10)  # Exclude very short messages
            ].copy()
            
            if len(future_messages) == 0:
                continue
            
            # For each reviewer, find their first response
            for reviewer in self.feedback_givers:
                reviewer_msgs = future_messages[future_messages['sender'] == reviewer]
                
                if len(reviewer_msgs) > 0:
                    first_response = reviewer_msgs.iloc[0]
                    time_gap_hours = (first_response['timestamp'] - image_time).total_seconds() / 3600
                    
                    all_responses.append({
                        'image_idx': idx,
                        'image_line_number': image_row['line_number'],
                        'image_timestamp': image_time,
                        'image_sender': image_sender,
                        'image_filename': image_row['attachment_list'],
                        'reviewer': reviewer,
                        'response_time_hours': time_gap_hours,
                        'response_line_number': first_response['line_number'],
                        'response_timestamp': first_response['timestamp'],
                        'response_text': first_response['text'][:150]  # First 150 chars
                    })
        
        self.all_responses_df = pd.DataFrame(all_responses)
        
        # Analyze coverage at different time windows
        print("⏱️  COVERAGE AT DIFFERENT TIME WINDOWS")
        print("-" * 80)
        print("(What % of images get feedback within each window?)")
        print()
        
        window_stats = []
        
        for window_hours in time_windows:
            # Count images that got at least 1 response within this window
            images_with_response = self.all_responses_df[
                self.all_responses_df['response_time_hours'] <= window_hours
            ]['image_idx'].nunique()
            
            coverage_pct = (images_with_response / len(image_messages)) * 100
            
            # Count responses within window per reviewer
            reviewer_breakdown = []
            for reviewer in self.feedback_givers:
                reviewer_responses = self.all_responses_df[
                    (self.all_responses_df['reviewer'] == reviewer) &
                    (self.all_responses_df['response_time_hours'] <= window_hours)
                ]
                reviewer_coverage = (len(reviewer_responses) / len(image_messages)) * 100
                reviewer_breakdown.append(f"{reviewer}: {reviewer_coverage:.1f}%")
            
            print(f"📌 {window_hours}-hour window:")
            print(f"   Overall coverage: {coverage_pct:.1f}% ({images_with_response}/{len(image_messages)} images)")
            print(f"   Per-reviewer: {', '.join(reviewer_breakdown)}")
            print()
            
            window_stats.append({
                'window_hours': window_hours,
                'images_covered': images_with_response,
                'coverage_pct': coverage_pct
            })
        
        self.window_stats_df = pd.DataFrame(window_stats)
        print()
        
        # Detailed per-reviewer statistics
        print("👥 DETAILED PER-REVIEWER STATISTICS")
        print("-" * 80)
        
        for reviewer in self.feedback_givers:
            reviewer_data = self.all_responses_df[
                self.all_responses_df['reviewer'] == reviewer
            ]
            
            if len(reviewer_data) == 0:
                print(f"\n{reviewer}: ❌ No responses found")
                continue
            
            print(f"\n{reviewer}:")
            print(f"  Total responses: {len(reviewer_data)}/{len(image_messages)} images ({len(reviewer_data)/len(image_messages)*100:.1f}%)")
            print(f"  Response time statistics:")
            print(f"    Median: {reviewer_data['response_time_hours'].median():.1f} hours")
            print(f"    Mean: {reviewer_data['response_time_hours'].mean():.1f} hours")
            print(f"    25th percentile: {reviewer_data['response_time_hours'].quantile(0.25):.1f} hours")
            print(f"    75th percentile: {reviewer_data['response_time_hours'].quantile(0.75):.1f} hours")
            print(f"    90th percentile: {reviewer_data['response_time_hours'].quantile(0.90):.1f} hours")
            
            # Show distribution in buckets
            print(f"  Response time distribution:")
            within_3h = (reviewer_data['response_time_hours'] <= 3).sum()
            within_6h = ((reviewer_data['response_time_hours'] > 3) & (reviewer_data['response_time_hours'] <= 6)).sum()
            within_12h = ((reviewer_data['response_time_hours'] > 6) & (reviewer_data['response_time_hours'] <= 12)).sum()
            within_24h = ((reviewer_data['response_time_hours'] > 12) & (reviewer_data['response_time_hours'] <= 24)).sum()
            beyond_24h = (reviewer_data['response_time_hours'] > 24).sum()
            
            print(f"    ≤3 hours: {within_3h} ({within_3h/len(reviewer_data)*100:.1f}%)")
            print(f"    3-6 hours: {within_6h} ({within_6h/len(reviewer_data)*100:.1f}%)")
            print(f"    6-12 hours: {within_12h} ({within_12h/len(reviewer_data)*100:.1f}%)")
            print(f"    12-24 hours: {within_24h} ({within_24h/len(reviewer_data)*100:.1f}%)")
            print(f"    >24 hours: {beyond_24h} ({beyond_24h/len(reviewer_data)*100:.1f}%)")
        
        print()
        print()
    
    
    def analyze_batch_behavior(self):
        """
        Detect image batches and analyze reviewer response patterns to batches.
        """
        print("="*80)
        print("STEP 2B: BATCH DETECTION & RESPONSE ANALYSIS")
        print("="*80)
        print()
        
        # Get image messages
        image_messages = self.df[
            (self.df['has_image']) & 
            (self.df['is_work_poster'])
        ].sort_values('timestamp').reset_index(drop=True)
        
        # Detect batches (same sender, <10 min apart)
        batches = []
        current_batch = []
        
        for idx, row in image_messages.iterrows():
            if idx == 0:
                current_batch = [{'idx': idx, 'row': row}]
                continue
            
            prev_row = image_messages.iloc[idx - 1]
            time_gap_minutes = (row['timestamp'] - prev_row['timestamp']).total_seconds() / 60
            same_sender = row['sender'] == prev_row['sender']
            
            if same_sender and time_gap_minutes < 10:
                current_batch.append({'idx': idx, 'row': row})
            else:
                if len(current_batch) > 1:
                    batches.append(current_batch)
                current_batch = [{'idx': idx, 'row': row}]
        
        if len(current_batch) > 1:
            batches.append(current_batch)
        
        print(f"📦 BATCH STATISTICS")
        print("-" * 80)
        
        total_batched_images = sum(len(batch) for batch in batches)
        singleton_images = len(image_messages) - total_batched_images
        
        print(f"Total images: {len(image_messages)}")
        print(f"Singleton images: {singleton_images} ({singleton_images/len(image_messages)*100:.1f}%)")
        print(f"Batched images: {total_batched_images} ({total_batched_images/len(image_messages)*100:.1f}%)")
        print(f"Number of batches: {len(batches)}")
        
        if len(batches) > 0:
            batch_sizes = [len(b) for b in batches]
            print(f"Average batch size: {np.mean(batch_sizes):.1f} images")
            print(f"Batch size range: {min(batch_sizes)} to {max(batch_sizes)} images")
        
        print()
        
        # Analyze how reviewers respond to batches vs singletons
        print("🔍 REVIEWER RESPONSE TO BATCHES VS SINGLETONS")
        print("-" * 80)
        
        # Tag each image as batch or singleton
        batch_image_indices = set()
        for batch in batches:
            for item in batch:
                batch_image_indices.add(item['row']['line_number'])
        
        if hasattr(self, 'all_responses_df'):
            self.all_responses_df['is_batch_image'] = self.all_responses_df['image_line_number'].isin(batch_image_indices)
            
            batch_responses = self.all_responses_df[self.all_responses_df['is_batch_image']]
            singleton_responses = self.all_responses_df[~self.all_responses_df['is_batch_image']]
            
            print(f"Responses to batch images: {len(batch_responses)}")
            print(f"  Avg response time: {batch_responses['response_time_hours'].mean():.1f} hours")
            print()
            print(f"Responses to singleton images: {len(singleton_responses)}")
            print(f"  Avg response time: {singleton_responses['response_time_hours'].mean():.1f} hours")
        
        # Save batch info
        batch_records = []
        for batch_id, batch in enumerate(batches):
            batch_records.append({
                'batch_id': batch_id,
                'sender': batch[0]['row']['sender'],
                'start_time': batch[0]['row']['timestamp'],
                'end_time': batch[-1]['row']['timestamp'],
                'num_images': len(batch),
                'duration_minutes': (batch[-1]['row']['timestamp'] - batch[0]['row']['timestamp']).total_seconds() / 60,
                'image_line_numbers': ','.join(str(item['row']['line_number']) for item in batch)
            })
        
        self.batches_df = pd.DataFrame(batch_records)
        
        print()
        print()
    
    
    def generate_recommendations(self):
        """
        Generate actionable recommendations based on analysis.
        """
        print("="*80)
        print("STEP 2C: RECOMMENDATIONS & DIAGNOSTICS")
        print("="*80)
        print()
        
        if not hasattr(self, 'all_responses_df') or len(self.all_responses_df) == 0:
            print("⚠️  No response data available")
            return
        
        print("💡 RECOMMENDED TIME WINDOWS")
        print("-" * 80)
        
        # Find optimal window based on coverage/precision tradeoff
        # Goal: capture most responses without too much time
        
        nikita_data = self.all_responses_df[self.all_responses_df['reviewer'] == 'Nikita Khanna']
        anmol_data = self.all_responses_df[self.all_responses_df['reviewer'] == 'Anmol']
        rupika_data = self.all_responses_df[self.all_responses_df['reviewer'] == 'rupika Moxie']
        
        print("\n🎯 Nikita-focused strategy (fastest responder):")
        if len(nikita_data) > 0:
            nik_median = nikita_data['response_time_hours'].median()
            nik_75th = nikita_data['response_time_hours'].quantile(0.75)
            nik_90th = nikita_data['response_time_hours'].quantile(0.90)
            
            print(f"   Conservative window: {nik_median:.1f} hours (captures 50% of Nikita responses)")
            print(f"   Balanced window: {nik_75th:.1f} hours (captures 75% of Nikita responses)")
            print(f"   Aggressive window: {nik_90th:.1f} hours (captures 90% of Nikita responses)")
        
        print("\n🎯 Multi-reviewer strategy (all 3 reviewers):")
        all_median = self.all_responses_df['response_time_hours'].median()
        all_75th = self.all_responses_df['response_time_hours'].quantile(0.75)
        all_90th = self.all_responses_df['response_time_hours'].quantile(0.90)
        
        print(f"   Conservative window: {all_median:.1f} hours (captures 50% of all responses)")
        print(f"   Balanced window: {all_75th:.1f} hours (captures 75% of all responses)")
        print(f"   Aggressive window: {all_90th:.1f} hours (captures 90% of all responses)")
        
        print()
        print()
        
        # Quality diagnostics
        print("🔍 QUALITY DIAGNOSTICS")
        print("-" * 80)
        
        # Flag suspiciously long response times
        long_responses = self.all_responses_df[self.all_responses_df['response_time_hours'] > 48]
        print(f"⚠️  Responses >48 hours: {len(long_responses)} ({len(long_responses)/len(self.all_responses_df)*100:.1f}%)")
        print(f"   These are likely NOT feedback (too delayed)")
        print(f"   Recommendation: Exclude these from linkage")
        print()
        
        # Show sample of fast responses for manual verification
        print("✅ SAMPLE FAST RESPONSES (for manual verification):")
        print("   (Check if these look like real feedback)")
        print()
        
        fast_responses = self.all_responses_df[
            self.all_responses_df['response_time_hours'] <= 6
        ].sample(min(10, len(self.all_responses_df)))
        
        for _, row in fast_responses.iterrows():
            print(f"   Image: {row['image_filename']}")
            print(f"   Posted by: {row['image_sender']} at {row['image_timestamp']}")
            print(f"   Response: {row['reviewer']} after {row['response_time_hours']:.1f}h")
            print(f"   Text: \"{row['response_text']}\"")
            print()
        
        print()
    
    
    #def export_results(self, output_dir='../output'):
    #    """Export all analysis results."""
    #    Path(output_dir).mkdir(exist_ok=True)
    #    
    #    print("="*80)
    #    print("EXPORTING RESULTS")
    #    print("="*80)
    #    print()
    #    
    #    # Export all responses
    #    if hasattr(self, 'all_responses_df'):
    #        self.all_responses_df.to_csv(
    #            f'{output_dir}/step2_narrowed_responses.csv',
    #            index=False
    #        )
    #        print(f"✅ step2_narrowed_responses.csv ({len(self.all_responses_df)} rows)")
    #    
    #    # Export window statistics
    #    if hasattr(self, 'window_stats_df'):
    #        self.window_stats_df.to_csv(
    #            f'{output_dir}/step2_window_coverage.csv',
    #            index=False
    #        )
    #        print(f"✅ step2_window_coverage.csv ({len(self.window_stats_df)} rows)")
    #    
    #    # Export batches
    #    if hasattr(self, 'batches_df'):
    #        self.batches_df.to_csv(
    #            f'{output_dir}/step2_narrowed_batches.csv',
    #            index=False
    #        )
    #        print(f"✅ step2_narrowed_batches.csv ({len(self.batches_df)} rows)")
    #    
    #    # Export high-quality subset (responses within 24h)
    #    if hasattr(self, 'all_responses_df'):
    #        high_quality = self.all_responses_df[
    #            self.all_responses_df['response_time_hours'] <= 24
    #        ]
    #        high_quality.to_csv(
    #            f'{output_dir}/step2_high_quality_responses.csv',
    #            index=False
    #        )
    #        print(f"✅ step2_high_quality_responses.csv ({len(high_quality)} rows)")
    #        print(f"   (Only responses within 24 hours)")
    #    
    #    print()


if __name__ == "__main__":
    print("="*80)
    print("STEP 2: NARROWED TEMPORAL ANALYSIS (REVISED)")
    print("="*80)
    print("Focus: Nikita, Anmol, rupika only")
    print("Filters: Exclude self-replies, very short messages")
    print("="*80)
    print()
    
    # Load data
    df = pd.read_csv('../output/step1_parsed_messages.csv', parse_dates=['timestamp'])
    
    # Initialize
    analyzer = NarrowedReviewerAnalyzer(df)
    
    # Run analysis
    analyzer.analyze_with_time_windows()
    analyzer.analyze_batch_behavior()
    analyzer.generate_recommendations()
    
    # Export
    # analyzer.export_results()
    
    print("="*80)
    print("✅ STEP 2 (NARROWED) COMPLETE")
    print("="*80)
    print()
    print("WHAT WE LEARNED:")
    print("  • Coverage at different time windows (3h, 6h, 12h, 24h, etc.)")
    print("  • Detailed statistics for 3 primary reviewers")
    print("  • Batch vs singleton response patterns")
    print("  • Quality diagnostics and sample verification")
    print()
    print("NEXT ACTIONS:")
    print("  1. Review step2_narrowed_responses.csv - check sample responses")
    print("  2. Look at step2_high_quality_responses.csv - these are your best candidates")
    print("  3. Based on coverage stats, choose a time window (recommend 6-12 hours)")
    print("  4. Proceed to Step 3 with chosen window and high-quality subset")