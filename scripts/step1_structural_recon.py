"""
STEP 1: Structural Reconnaissance
Parse WhatsApp chat export and produce baseline statistics.
No interpretation. Only counting and structure.
"""

import re
from datetime import datetime
from collections import Counter, defaultdict
import pandas as pd
from pathlib import Path


class WhatsAppParser:
    """
    Parses WhatsApp chat exports into structured records.
    Handles common format variations and multi-line messages.
    """
    
    def __init__(self):
        # WhatsApp message pattern: [DD/MM/YYYY, HH:MM:SS] Sender: Message
        self.message_pattern = re.compile(
            r'^\[?(\d{1,2}/\d{1,2}/\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?)\]?\s+([^:]+):\s+(.*)$'
        )
        
        # Attachment pattern: <attached: filename>
        self.attachment_pattern = re.compile(r'<attached:\s*([^>]+)>')
        
    def parse_chat(self, filepath):
        """Parse WhatsApp chat file into structured messages."""
        messages = []
        current_message = None
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.rstrip('\n')
                
                match = self.message_pattern.match(line)
                
                if match:
                    if current_message:
                        messages.append(current_message)
                    
                    date_str, time_str, sender, text = match.groups()
                    timestamp = self._parse_timestamp(date_str, time_str, line_num)
                    attachments = self.attachment_pattern.findall(text)
                    
                    current_message = {
                        'line_number': line_num,
                        'timestamp': timestamp,
                        'sender': sender.strip(),
                        'text': text.strip(),
                        'attachments': attachments,
                        'is_system': self._is_system_message(sender, text)
                    }
                else:
                    if current_message:
                        current_message['text'] += '\n' + line
                        new_attachments = self.attachment_pattern.findall(line)
                        current_message['attachments'].extend(new_attachments)
        
        if current_message:
            messages.append(current_message)
        
        return messages
    
    def _parse_timestamp(self, date_str, time_str, line_num):
        """Parse timestamp with multiple format support."""
        formats = [
            ('%d/%m/%Y', '%H:%M:%S'),
            ('%d/%m/%Y', '%H:%M'),
            ('%d/%m/%y', '%H:%M:%S'),
            ('%d/%m/%y', '%H:%M'),
            ('%m/%d/%Y', '%H:%M:%S'),
            ('%m/%d/%Y', '%H:%M'),
        ]
        
        for date_fmt, time_fmt in formats:
            try:
                dt_str = f"{date_str} {time_str}"
                return datetime.strptime(dt_str, f"{date_fmt} {time_fmt}")
            except ValueError:
                continue
        
        print(f"⚠️  WARNING: Could not parse timestamp at line {line_num}: [{date_str}, {time_str}]")
        return None
    
    def _is_system_message(self, sender, text):
        """Detect WhatsApp system messages."""
        system_keywords = [
            'Messages and calls are end-to-end encrypted',
            'created group',
            'changed the subject',
            'left',
            'added',
            'removed',
            'security code changed'
        ]
        return any(keyword in text.lower() for keyword in system_keywords)


class StructuralAnalyzer:
    """Analyze parsed messages for structural properties."""
    
    def __init__(self, messages):
        self.messages = messages
        self.df = pd.DataFrame(messages)
        
        self.valid_messages = self.df[
            (~self.df['is_system']) & 
            (self.df['timestamp'].notna())
        ].copy()
    
    def generate_report(self):
        """Generate complete structural reconnaissance report."""
        
        print("="*80)
        print("STEP 1: STRUCTURAL RECONNAISSANCE REPORT")
        print("="*80)
        print()
        
        # 1. BASIC COUNTS
        print("📊 BASIC COUNTS")
        print("-" * 40)
        print(f"Total lines parsed: {len(self.messages)}")
        print(f"Valid messages: {len(self.valid_messages)}")
        print(f"System messages: {self.df['is_system'].sum()}")
        print(f"Unparseable timestamps: {self.df['timestamp'].isna().sum()}")
        print()
        
        # 2. ATTACHMENT STATISTICS
        print("📎 ATTACHMENT STATISTICS")
        print("-" * 40)
        total_attachments = self.valid_messages['attachments'].apply(len).sum()
        messages_with_attachments = (self.valid_messages['attachments'].apply(len) > 0).sum()
        print(f"Total image attachments: {total_attachments}")
        print(f"Messages with attachments: {messages_with_attachments}")
        print(f"Messages with >1 attachment: {(self.valid_messages['attachments'].apply(len) > 1).sum()}")
        print()
        
        # 3. SENDER DISTRIBUTION
        print("👥 SENDER DISTRIBUTION")
        print("-" * 40)
        sender_counts = self.valid_messages['sender'].value_counts()
        print(sender_counts)
        print()
        
        # 4. SENDER-ATTACHMENT BREAKDOWN
        print("👥📎 WHO SENDS IMAGES?")
        print("-" * 40)
        sender_image_counts = self.valid_messages.groupby('sender')['attachments'].apply(
            lambda x: sum(len(att) for att in x)
        ).sort_values(ascending=False)
        print(sender_image_counts)
        print()
        
        # 5. TEMPORAL DISTRIBUTION
        print("📅 TEMPORAL DISTRIBUTION")
        print("-" * 40)
        self.valid_messages['date'] = self.valid_messages['timestamp'].dt.date
        self.valid_messages['month'] = self.valid_messages['timestamp'].dt.to_period('M')
        
        print(f"Date range: {self.valid_messages['timestamp'].min()} to {self.valid_messages['timestamp'].max()}")
        print(f"Total days covered: {(self.valid_messages['timestamp'].max() - self.valid_messages['timestamp'].min()).days}")
        print()
        
        print("Messages per month:")
        monthly = self.valid_messages['month'].value_counts().sort_index()
        print(monthly)
        print()
        
        # 6. IMAGE POSTING TEMPORAL PATTERN
        print("📅📎 IMAGE POSTING OVER TIME")
        print("-" * 40)
        image_messages = self.valid_messages[self.valid_messages['attachments'].apply(len) > 0].copy()
        image_messages['month'] = image_messages['timestamp'].dt.to_period('M')
        monthly_images = image_messages['month'].value_counts().sort_index()
        print(monthly_images)
        print()
        
        # 7. DATA QUALITY FLAGS
        print("⚠️  DATA QUALITY FLAGS")
        print("-" * 40)
        
        multiline_count = (self.valid_messages['text'].str.contains('\n')).sum()
        print(f"Multi-line messages: {multiline_count}")
        
        multi_attach = (self.valid_messages['attachments'].apply(len) > 1).sum()
        print(f"Messages with >1 image: {multi_attach}")
        
        short_messages = (self.valid_messages['text'].str.len() < 20).sum()
        print(f"Very short messages (<20 chars): {short_messages}")
        
        print()
        
        return {
            'total_messages': len(self.valid_messages),
            'total_attachments': total_attachments,
            'date_range': (self.valid_messages['timestamp'].min(), 
                          self.valid_messages['timestamp'].max()),
            'senders': sender_counts.to_dict(),
            'quality_flags': {
                'multiline': multiline_count,
                'multi_attach': multi_attach,
                'short_messages': short_messages
            }
        }
    
    #def export_structured_data(self, output_dir='../output'):
    #    """Export parsed data to CSV for inspection."""
    #    Path(output_dir).mkdir(exist_ok=True)
    #    
    #    export_df = self.valid_messages.copy()
    #    export_df['num_attachments'] = export_df['attachments'].apply(len)
    #    export_df['attachment_list'] = export_df['attachments'].apply(lambda x: '; '.join(x))
    #    
    #    export_cols = ['line_number', 'timestamp', 'sender', 'text', 'num_attachments', 'attachment_list']
    #    export_df[export_cols].to_csv(f'{output_dir}/step1_parsed_messages.csv', index=False)
    #    
    #    image_df = export_df[export_df['num_attachments'] > 0][export_cols]
    #    image_df.to_csv(f'{output_dir}/step1_image_messages.csv', index=False)
    #    
    #    print(f"✅ Exported structured data to {output_dir}/")
    #    print(f"   - step1_parsed_messages.csv ({len(export_df)} rows)")
    #    print(f"   - step1_image_messages.csv ({len(image_df)} rows)")


if __name__ == "__main__":
    CHAT_FILE = "../_chat.txt"  # Relative path from scripts/ folder
    
    print("Starting Step 1: Structural Reconnaissance...")
    print()
    
    parser = WhatsAppParser()
    messages = parser.parse_chat(CHAT_FILE)
    
    analyzer = StructuralAnalyzer(messages)
    report = analyzer.generate_report()
    
    # analyzer.export_structured_data()
    
    print()
    print("="*80)
    print("✅ STEP 1 COMPLETE")
    print("="*80)
    print()
    print("WHAT WE LEARNED:")
    print(f"  • {report['total_messages']} valid messages")
    print(f"  • {report['total_attachments']} image attachments")
    print(f"  • Date range: {report['date_range'][0]} to {report['date_range'][1]}")
    print()
    print("WHAT REMAINS UNCERTAIN:")
    print("  • Whether messages reference images explicitly or implicitly")
    print("  • Appropriate time window for image-feedback linkage")
    print("  • Whether multi-image posts are related or independent")
    print()
    print("NEXT STEP: Review the exported CSVs in output/ folder")