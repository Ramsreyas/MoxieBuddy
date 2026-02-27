"""
STEP 2: Temporal Behavior Analysis (Multi-Reviewer)
Analyze response patterns for multiple feedback givers.
Identify batches, sessions, and derive time windows.
"""

import pandas as pd
import numpy as np
from datetime import timedelta
from pathlib import Path


class MultiReviewerAnalyzer:
    """
    Analyze temporal behavior with multiple feedback givers.
    """
    
    def __init__(self, messages_df):
        self.df = messages_df.copy()
        
        # Define reviewer groups
        self.feedback_givers = [
            'Nikita Khanna',
            'Anmol',
            'Harsh Jain Moxie',
            'rupika Moxie',
            'Twinkle Moxie',
            '~ Sunaina Shetty'
        ]
        
        # Identify work posters (everyone else who posts images)
        image_posters = self.df[self.df['num_attachments'] > 0]['sender'].unique()
        self.work_posters = [s for s in image_posters if s not in self.feedback_givers]
        
        # Add helper columns
        self.df['is_feedback_giver'] = self.df['sender'].isin(self.feedback_givers)
        self.df['is_work_poster'] = self.df['sender'].isin(self.work_posters)
        self.df['has_image'] = self.df['num_attachments'] > 0
        
        # Sort by timestamp
        self.df = self.df.sort_values('timestamp').reset_index(drop=True)
    
    
    def analyze_section_a(self):
        """
        SECTION A: Per-Reviewer Response Pattern Analysis
        """
        print("="*80)
        print("STEP 2A: PER-REVIEWER RESPONSE PATTERN ANALYSIS")
        print("="*80)
        print()
        
        # Get all images posted by work posters
        image_messages = self.df[
            (self.df['has_image']) & 
            (self.df['is_work_poster'])
        ].copy()
        
        print(f"📊 Analyzing {len(image_messages)} images posted by work posters")
        print()
        
        # For each image, find responses from each reviewer
        reviewer_stats = []
        image_coverage = []
        
        for idx, image_row in image_messages.iterrows():
            image_time = image_row['timestamp']
            image_sender = image_row['sender']
            
            # Find all messages after this image
            future_messages = self.df[
                (self.df['timestamp'] > image_time) &
                (self.df['sender'] != image_sender)  # Exclude self-replies
            ].copy()
            
            if len(future_messages) == 0:
                continue
            
            # Track which reviewers responded and when
            reviewers_responded = []
            
            for reviewer in self.feedback_givers:
                reviewer_msgs = future_messages[future_messages['sender'] == reviewer]
                
                if len(reviewer_msgs) > 0:
                    first_response = reviewer_msgs.iloc[0]
                    time_gap = (first_response['timestamp'] - image_time).total_seconds() / 60  # minutes
                    
                    reviewer_stats.append({
                        'image_idx': idx,
                        'image_timestamp': image_time,
                        'image_sender': image_sender,
                        'reviewer': reviewer,
                        'response_time_minutes': time_gap,
                        'response_text': first_response['text'][:100]  # First 100 chars
                    })
                    
                    reviewers_responded.append(reviewer)
            
            # Track coverage for this image
            image_coverage.append({
                'image_idx': idx,
                'image_timestamp': image_time,
                'image_sender': image_sender,
                'num_reviewers': len(reviewers_responded),
                'reviewers': ', '.join(reviewers_responded)
            })
        
        # Convert to DataFrames
        self.reviewer_responses_df = pd.DataFrame(reviewer_stats)
        self.image_coverage_df = pd.DataFrame(image_coverage)
        
        # Generate per-reviewer statistics
        print("👥 PER-REVIEWER RESPONSE STATISTICS")
        print("-" * 80)
        
        for reviewer in self.feedback_givers:
            reviewer_data = self.reviewer_responses_df[
                self.reviewer_responses_df['reviewer'] == reviewer
            ]
            
            if len(reviewer_data) == 0:
                print(f"\n{reviewer}:")
                print(f"  ❌ No responses found")
                continue
            
            response_rate = (len(reviewer_data) / len(image_messages)) * 100
            median_time = reviewer_data['response_time_minutes'].median()
            p90_time = reviewer_data['response_time_minutes'].quantile(0.90)
            
            print(f"\n{reviewer}:")
            print(f"  Response rate: {response_rate:.1f}% ({len(reviewer_data)}/{len(image_messages)} images)")
            print(f"  Median response time: {median_time:.1f} minutes ({median_time/60:.1f} hours)")
            print(f"  90th percentile: {p90_time:.1f} minutes ({p90_time/60:.1f} hours)")
            print(f"  Fastest response: {reviewer_data['response_time_minutes'].min():.1f} minutes")
            print(f"  Slowest response: {reviewer_data['response_time_minutes'].max():.1f} minutes")
        
        print()
        print()
        
        # Coverage analysis
        print("📊 REVIEWER COVERAGE ANALYSIS")
        print("-" * 80)
        
        coverage_dist = self.image_coverage_df['num_reviewers'].value_counts().sort_index()
        
        for num_reviewers, count in coverage_dist.items():
            percentage = (count / len(image_messages)) * 100
            print(f"Images with {num_reviewers} reviewer(s): {count} ({percentage:.1f}%)")
        
        print()
        
        # Most common reviewer
        if len(self.reviewer_responses_df) > 0:
            primary_reviewer = self.reviewer_responses_df['reviewer'].value_counts().iloc[0]
            primary_count = self.reviewer_responses_df['reviewer'].value_counts().values[0]
            primary_pct = (primary_count / len(image_messages)) * 100
            
            print(f"Most active reviewer: {primary_reviewer}")
            print(f"  Responded to {primary_count} images ({primary_pct:.1f}%)")
        
        print()
        print()
        
        # Response order analysis
        print("🔢 RESPONSE ORDER ANALYSIS")
        print("-" * 80)
        print("(Who responds first when multiple reviewers comment on same image?)")
        print()
        
        # For images with multiple reviewers, who was first?
        multi_reviewer_images = self.image_coverage_df[
            self.image_coverage_df['num_reviewers'] > 1
        ]['image_idx'].values
        
        first_responders = []
        
        for img_idx in multi_reviewer_images:
            img_responses = self.reviewer_responses_df[
                self.reviewer_responses_df['image_idx'] == img_idx
            ].sort_values('response_time_minutes')
            
            if len(img_responses) > 0:
                first_responders.append(img_responses.iloc[0]['reviewer'])
        
        if first_responders:
            first_responder_counts = pd.Series(first_responders).value_counts()
            print("First responder frequency (for multi-reviewer images):")
            for reviewer, count in first_responder_counts.items():
                pct = (count / len(first_responders)) * 100
                print(f"  {reviewer}: {count} times ({pct:.1f}%)")
        else:
            print("  No multi-reviewer images found")
        
        print()
        print()
    
    
    def analyze_section_b(self):
        """
        SECTION B: Batch Detection & Conversation Sessions
        """
        print("="*80)
        print("STEP 2B: BATCH DETECTION & CONVERSATION SESSIONS")
        print("="*80)
        print()
        
        # Get image messages from work posters
        image_messages = self.df[
            (self.df['has_image']) & 
            (self.df['is_work_poster'])
        ].sort_values('timestamp').reset_index(drop=True)
        
        # Detect batches (rapid consecutive posts from same sender)
        batches = []
        current_batch = []
        
        for idx, row in image_messages.iterrows():
            if idx == 0:
                current_batch = [row]
                continue
            
            prev_row = image_messages.iloc[idx - 1]
            time_gap = (row['timestamp'] - prev_row['timestamp']).total_seconds() / 60  # minutes
            same_sender = row['sender'] == prev_row['sender']
            
            # Batch criteria: same sender, <10 minutes apart
            if same_sender and time_gap < 10:
                current_batch.append(row)
            else:
                # Save previous batch if it has >1 image
                if len(current_batch) > 1:
                    batches.append({
                        'batch_id': len(batches),
                        'sender': current_batch[0]['sender'],
                        'start_time': current_batch[0]['timestamp'],
                        'end_time': current_batch[-1]['timestamp'],
                        'num_images': len(current_batch),
                        'duration_minutes': (current_batch[-1]['timestamp'] - current_batch[0]['timestamp']).total_seconds() / 60,
                        'image_indices': [r['line_number'] for r in current_batch]
                    })
                
                # Start new batch
                current_batch = [row]
        
        # Don't forget last batch
        if len(current_batch) > 1:
            batches.append({
                'batch_id': len(batches),
                'sender': current_batch[0]['sender'],
                'start_time': current_batch[0]['timestamp'],
                'end_time': current_batch[-1]['timestamp'],
                'num_images': len(current_batch),
                'duration_minutes': (current_batch[-1]['timestamp'] - current_batch[0]['timestamp']).total_seconds() / 60,
                'image_indices': [r['line_number'] for r in current_batch]
            })
        
        self.batches_df = pd.DataFrame(batches)
        
        # Report batch statistics
        print("📦 IMAGE BATCH DETECTION")
        print("-" * 80)
        
        if len(batches) > 0:
            total_batched_images = self.batches_df['num_images'].sum()
            singleton_images = len(image_messages) - total_batched_images
            
            print(f"Total images analyzed: {len(image_messages)}")
            print(f"Singleton images (posted alone): {singleton_images} ({singleton_images/len(image_messages)*100:.1f}%)")
            print(f"Batched images: {total_batched_images} ({total_batched_images/len(image_messages)*100:.1f}%)")
            print(f"Number of batches: {len(batches)}")
            print()
            print("Batch size distribution:")
            batch_sizes = self.batches_df['num_images'].value_counts().sort_index()
            for size, count in batch_sizes.items():
                print(f"  {size} images: {count} batches")
            
            print()
            print("Batch duration statistics:")
            print(f"  Median: {self.batches_df['duration_minutes'].median():.1f} minutes")
            print(f"  Mean: {self.batches_df['duration_minutes'].mean():.1f} minutes")
            print(f"  Max: {self.batches_df['duration_minutes'].max():.1f} minutes")
        else:
            print("No batches detected (all images posted >10 minutes apart)")
        
        print()
        print()
        
        # Conversation session detection
        print("💬 CONVERSATION SESSION DETECTION")
        print("-" * 80)
        print("(Identifying discussion windows around images)")
        print()
        
        # Define session boundary: 2 hours of silence
        SESSION_GAP_MINUTES = 120
        
        sessions = []
        current_session_msgs = []
        
        for idx, row in self.df.iterrows():
            if idx == 0:
                current_session_msgs = [row]
                continue
            
            prev_row = self.df.iloc[idx - 1]
            time_gap = (row['timestamp'] - prev_row['timestamp']).total_seconds() / 60
            
            if time_gap > SESSION_GAP_MINUTES:
                # Save previous session
                if current_session_msgs:
                    num_images = sum(1 for m in current_session_msgs if m['has_image'])
                    num_reviewers = len(set(m['sender'] for m in current_session_msgs if m['sender'] in self.feedback_givers))
                    
                    sessions.append({
                        'session_id': len(sessions),
                        'start_time': current_session_msgs[0]['timestamp'],
                        'end_time': current_session_msgs[-1]['timestamp'],
                        'num_messages': len(current_session_msgs),
                        'num_images': num_images,
                        'num_reviewers': num_reviewers,
                        'duration_minutes': (current_session_msgs[-1]['timestamp'] - current_session_msgs[0]['timestamp']).total_seconds() / 60
                    })
                
                # Start new session
                current_session_msgs = [row]
            else:
                current_session_msgs.append(row)
        
        # Last session
        if current_session_msgs:
            num_images = sum(1 for m in current_session_msgs if m['has_image'])
            num_reviewers = len(set(m['sender'] for m in current_session_msgs if m['sender'] in self.feedback_givers))
            
            sessions.append({
                'session_id': len(sessions),
                'start_time': current_session_msgs[0]['timestamp'],
                'end_time': current_session_msgs[-1]['timestamp'],
                'num_messages': len(current_session_msgs),
                'num_images': num_images,
                'num_reviewers': num_reviewers,
                'duration_minutes': (current_session_msgs[-1]['timestamp'] - current_session_msgs[0]['timestamp']).total_seconds() / 60
            })
        
        self.sessions_df = pd.DataFrame(sessions)
        
        print(f"Total conversation sessions: {len(sessions)}")
        print(f"Session boundary threshold: {SESSION_GAP_MINUTES} minutes of silence")
        print()
        print("Session statistics:")
        print(f"  Median duration: {self.sessions_df['duration_minutes'].median():.1f} minutes")
        print(f"  Median messages per session: {self.sessions_df['num_messages'].median():.0f}")
        print(f"  Median images per session: {self.sessions_df['num_images'].median():.1f}")
        print(f"  Median reviewers per session: {self.sessions_df['num_reviewers'].median():.1f}")
        
        print()
        print()
    
    
    def analyze_section_c(self):
        """
        SECTION C: Time Window Recommendations
        """
        print("="*80)
        print("STEP 2C: TIME WINDOW RECOMMENDATIONS")
        print("="*80)
        print()
        
        if not hasattr(self, 'reviewer_responses_df') or len(self.reviewer_responses_df) == 0:
            print("⚠️  No reviewer response data available")
            return
        
        # Overall response time distribution
        all_response_times = self.reviewer_responses_df['response_time_minutes']
        
        print("⏱️  RESPONSE TIME DISTRIBUTION (ALL REVIEWERS)")
        print("-" * 80)
        
        percentiles = [10, 25, 50, 75, 90, 95]
        print("Percentile analysis:")
        for p in percentiles:
            val = all_response_times.quantile(p/100)
            print(f"  {p}th percentile: {val:.1f} minutes ({val/60:.1f} hours)")
        
        print()
        print(f"Mean: {all_response_times.mean():.1f} minutes ({all_response_times.mean()/60:.1f} hours)")
        print(f"Median: {all_response_times.median():.1f} minutes ({all_response_times.median()/60:.1f} hours)")
        print()
        
        # Recommended windows
        print("📋 RECOMMENDED TIME WINDOWS")
        print("-" * 80)
        print()
        
        conservative = all_response_times.quantile(0.50)  # 50th percentile
        balanced = all_response_times.quantile(0.75)       # 75th percentile
        comprehensive = all_response_times.quantile(0.90)  # 90th percentile
        
        print(f"🔹 CONSERVATIVE (50% coverage): {conservative:.0f} minutes ({conservative/60:.1f} hours)")
        print(f"   Captures the median response time")
        print(f"   Best for: High-confidence linkage, strict analysis")
        print(f"   Coverage: ~50% of all feedback")
        print()
        
        print(f"🔸 BALANCED (75% coverage): {balanced:.0f} minutes ({balanced/60:.1f} hours)")
        print(f"   Captures most same-day responses")
        print(f"   Best for: Standard analysis, good precision/recall balance")
        print(f"   Coverage: ~75% of all feedback")
        print()
        
        print(f"🔶 COMPREHENSIVE (90% coverage): {comprehensive:.0f} minutes ({comprehensive/60:.1f} hours)")
        print(f"   Captures nearly all responses including delayed ones")
        print(f"   Best for: Maximum data retention, exploratory analysis")
        print(f"   Coverage: ~90% of all feedback")
        print()
        
        # Per-reviewer window analysis
        print("👥 PER-REVIEWER WINDOW ANALYSIS")
        print("-" * 80)
        print("(Recommended windows if you want to prioritize specific reviewers)")
        print()
        
        for reviewer in self.feedback_givers:
            reviewer_data = self.reviewer_responses_df[
                self.reviewer_responses_df['reviewer'] == reviewer
            ]
            
            if len(reviewer_data) == 0:
                continue
            
            p50 = reviewer_data['response_time_minutes'].quantile(0.50)
            p90 = reviewer_data['response_time_minutes'].quantile(0.90)
            
            print(f"{reviewer}:")
            print(f"  50% window: {p50:.0f} minutes ({p50/60:.1f} hours)")
            print(f"  90% window: {p90:.0f} minutes ({p90/60:.1f} hours)")
        
        print()
        print()
    
    
    def export_results(self, output_dir='../output'):
        """Export all analysis results to CSV files."""
        Path(output_dir).mkdir(exist_ok=True)
        
        print("="*80)
        print("EXPORTING RESULTS")
        print("="*80)
        print()
        
        # Export reviewer responses
        if hasattr(self, 'reviewer_responses_df'):
            self.reviewer_responses_df.to_csv(
                f'{output_dir}/step2_reviewer_responses.csv',
                index=False
            )
            print(f"✅ Exported: step2_reviewer_responses.csv ({len(self.reviewer_responses_df)} rows)")
        
        # Export image coverage
        if hasattr(self, 'image_coverage_df'):
            self.image_coverage_df.to_csv(
                f'{output_dir}/step2_image_coverage.csv',
                index=False
            )
            print(f"✅ Exported: step2_image_coverage.csv ({len(self.image_coverage_df)} rows)")
        
        # Export batches
        if hasattr(self, 'batches_df') and len(self.batches_df) > 0:
            self.batches_df.to_csv(
                f'{output_dir}/step2_image_batches.csv',
                index=False
            )
            print(f"✅ Exported: step2_image_batches.csv ({len(self.batches_df)} rows)")
        
        # Export sessions
        if hasattr(self, 'sessions_df'):
            self.sessions_df.to_csv(
                f'{output_dir}/step2_conversation_sessions.csv',
                index=False
            )
            print(f"✅ Exported: step2_conversation_sessions.csv ({len(self.sessions_df)} rows)")
        
        print()


if __name__ == "__main__":
    print("Starting Step 2: Multi-Reviewer Temporal Analysis...")
    print()
    
    # Load data from Step 1
    df = pd.read_csv('../output/step1_parsed_messages.csv', parse_dates=['timestamp'])
    
    # Initialize analyzer
    analyzer = MultiReviewerAnalyzer(df)
    
    # Run all three sections
    analyzer.analyze_section_a()
    analyzer.analyze_section_b()
    analyzer.analyze_section_c()
    
    # Export results
    analyzer.export_results()
    
    print("="*80)
    print("✅ STEP 2 COMPLETE")
    print("="*80)
    print()
    print("WHAT WE LEARNED:")
    print("  • Response patterns for each of the 6 reviewers")
    print("  • Which images get feedback and from whom")
    print("  • Batch posting behavior and conversation sessions")
    print("  • Recommended time windows for linkage")
    print()
    print("WHAT REMAINS UNCERTAIN:")
    print("  • Whether messages explicitly reference images (Step 3)")
    print("  • What language patterns exist in feedback (Step 5)")
    print("  • Confidence level of potential linkages (Step 6)")
    print()
    print("NEXT STEP: Review the exported CSVs and terminal output.")
    print("Then confirm whether linkage appears feasible before proceeding to Step 3.")