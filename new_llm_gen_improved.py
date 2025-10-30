"""
Enhanced Persona Generation Pipeline with OpenAI GPT-4 Integration
Generates individual JSON and MD files for each user persona with evidence-based analysis.
"""

import re
import json
import os
from collections import defaultdict, Counter
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
from datetime import datetime
import pandas as pd
import numpy as np

# OpenAI API import
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("⚠️  OpenAI library not installed. Install with: pip install openai")

# Optional imports for enhanced analysis
try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False


@dataclass
class Persona:
    """Enhanced data structure to represent a comprehensive user persona"""
    user_id: str
    name: Optional[str] = None
    demographics: Dict[str, Any] = None
    communication_style: Dict[str, Any] = None
    interests: List[str] = None
    language_patterns: Dict[str, Any] = None
    behavioral_traits: List[str] = None
    conversation_metrics: Dict[str, Any] = None
    psychological_profile: Dict[str, Any] = None
    evidence_report: str = None
    original_text: str = None
    
    def __post_init__(self):
        """Initialize empty dictionaries and lists for None values"""
        if self.demographics is None:
            self.demographics = {}
        if self.communication_style is None:
            self.communication_style = {}
        if self.language_patterns is None:
            self.language_patterns = {}
        if self.conversation_metrics is None:
            self.conversation_metrics = {}
        if self.psychological_profile is None:
            self.psychological_profile = {}
        if self.interests is None:
            self.interests = []
        if self.behavioral_traits is None:
            self.behavioral_traits = []


class PersonaGenerationPipeline:
    """
    Complete pipeline for generating personas from conversation data
    """
    
    def __init__(self, openai_api_key: str = None):
        """Initialize the pipeline with optional OpenAI API key"""
        self.conversation_data = []
        self.raw_data = []
        self.personas = {}
        
        # API Key setup - Place your OpenAI API key here or set as environment variable
        self.openai_api_key = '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' or os.environ.get('OPENAI_API_KEY')
        
        # Initialize OpenAI client if API key is available
        self.openai_client = None
        if self.openai_api_key and HAS_OPENAI:
            try:
                self.openai_client = OpenAI(api_key=self.openai_api_key)
                print("✅ OpenAI client initialized successfully")
            except Exception as e:
                print(f"⚠️  Failed to initialize OpenAI client: {e}")
        
        # Enhanced stop words and analysis patterns
        self.stop_words = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            'is', 'was', 'are', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which'
        ])
        
        print("🚀 PERSONA GENERATION PIPELINE INITIALIZED")
        print("=" * 60)
        
    def stage_1_data_loading(self, csv_path: str = None, csv_data: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        STAGE 1: DATA LOADING & PREPROCESSING
        Load and preprocess conversation data from CSV file or data list
        """
        print("🔄 STAGE 1: DATA LOADING & PREPROCESSING")
        print("-" * 40)
        
        # Load data from CSV file if path provided
        if csv_path:
            print(f"  📂 Loading data from: {csv_path}")
            df = pd.read_csv(csv_path)
            csv_data = df.to_dict('records')
        
        if not csv_data:
            raise ValueError("No data provided. Please provide either csv_path or csv_data.")
        
        processed_data = []
        
        for idx, row in enumerate(csv_data):
            # Extract conversation text
            conversation_text = str(row.get('conversation', ''))
            
            # Skip if no conversation data
            if not conversation_text or conversation_text.lower() in ['nan', 'none', '']:
                print(f"⚠️  Skipping row {idx}: No conversation data")
                continue
            
            # Extract user ID from index or create one
            user_id = str(row.get('user', idx))
            
            # Create structured conversation entry
            processed_entry = {
                'user_id': user_id,
                'original_text': conversation_text,
                'demographics': {
                    'language': 'Unknown',  # Can be extracted from classification if available
                    'conversation_id': row.get('id', ''),
                    'classification': row.get('classification_json', '')
                },
                'conversation_stats': {
                    'conversation_length': row.get('conversation_length', 0),
                    'user_turn_count': row.get('user_turn_count', 0),
                    'total_characters': len(conversation_text)
                }
            }
            
            processed_data.append(processed_entry)
        
        self.raw_data = processed_data
        print(f"✅ Processed {len(processed_data)} users with conversation data")
        
        return processed_data
    
    def stage_2_conversation_parsing(self) -> List[Dict[str, Any]]:
        """
        STAGE 2: CONVERSATION PARSING & SEGMENTATION
        Parse conversation text into structured messages
        """
        print("\n🔍 STAGE 2: CONVERSATION PARSING & SEGMENTATION")
        print("-" * 45)
        
        conversation_data = []
        
        for user_data in self.raw_data:
            user_id = user_data['user_id']
            text = user_data['original_text']
            
            print(f"  📝 Parsing conversations for User {user_id}")
            
            # Parse conversation into messages
            messages = self._parse_conversation_text(text)
            
            # Add user context to each message
            for message in messages:
                message.update({
                    'user_id': user_id,
                    'demographics': user_data['demographics'],
                    'conversation_stats': user_data['conversation_stats']
                })
                conversation_data.append(message)
        
        self.conversation_data = conversation_data
        print(f"✅ Extracted {len(conversation_data)} total messages from conversations")
        
        return conversation_data
    
    def _parse_conversation_text(self, text: str) -> List[Dict[str, Any]]:
        """Parse conversation text into individual messages"""
        messages = []
        
        # Split by common conversation markers
        if any(marker in text for marker in ['Human:', 'Assistant:', 'User:', 'AI:', 'Bot:', 'System:']):
            lines = text.split('\n')
            current_speaker = None
            current_message = ""
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Check for speaker indicators
                speaker_match = re.match(r'^(Human|Assistant|User|AI|Bot|System):\s*(.*)', line, re.IGNORECASE)
                if speaker_match:
                    # Save previous message
                    if current_speaker and current_message.strip():
                        messages.append({
                            'speaker': current_speaker.lower(),
                            'message': current_message.strip(),
                            'message_length': len(current_message.strip().split())
                        })
                    
                    current_speaker = speaker_match.group(1).lower()
                    current_message = speaker_match.group(2)
                else:
                    current_message += " " + line
            
            # Don't forget last message
            if current_speaker and current_message.strip():
                messages.append({
                    'speaker': current_speaker.lower(),
                    'message': current_message.strip(),
                    'message_length': len(current_message.strip().split())
                })
        else:
            # Treat as single conversation block
            messages.append({
                'speaker': 'user',
                'message': text,
                'message_length': len(text.split())
            })
        
        return messages
    
    def stage_3_language_analysis(self) -> Dict[str, Dict[str, Any]]:
        """
        STAGE 3: LANGUAGE PATTERN ANALYSIS
        Analyze linguistic patterns for each user
        """
        print("\n📊 STAGE 3: LANGUAGE PATTERN ANALYSIS")
        print("-" * 40)
        
        user_language_patterns = defaultdict(lambda: {
            'vocabulary': [],
            'word_frequency': Counter(),
            'sentence_count': 0,
            'avg_sentence_length': 0,
            'question_count': 0,
            'exclamation_count': 0,
            'caps_words': 0,
            'total_words': 0,
            'unique_words': 0,
            'sentiment_scores': []
        })
        
        for message in self.conversation_data:
            user_id = message['user_id']
            text = message['message']
            speaker = message['speaker']
            
            # Only analyze user messages (not assistant responses)
            if speaker not in ['user', 'human']:
                continue
            
            # Word analysis
            words = re.findall(r'\b\w+\b', text.lower())
            user_language_patterns[user_id]['vocabulary'].extend(words)
            user_language_patterns[user_id]['word_frequency'].update(words)
            user_language_patterns[user_id]['total_words'] += len(words)
            
            # Sentence analysis
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            user_language_patterns[user_id]['sentence_count'] += len(sentences)
            
            # Pattern counting
            user_language_patterns[user_id]['question_count'] += text.count('?')
            user_language_patterns[user_id]['exclamation_count'] += text.count('!')
            user_language_patterns[user_id]['caps_words'] += sum(1 for word in words if word.isupper())
            
            # Sentiment analysis (if TextBlob available)
            if HAS_TEXTBLOB:
                try:
                    blob = TextBlob(text)
                    user_language_patterns[user_id]['sentiment_scores'].append(blob.sentiment.polarity)
                except:
                    pass
        
        # Calculate final metrics
        for user_id, patterns in user_language_patterns.items():
            patterns['unique_words'] = len(set(patterns['vocabulary']))
            patterns['vocabulary_richness'] = (
                patterns['unique_words'] / patterns['total_words'] 
                if patterns['total_words'] > 0 else 0
            )
            patterns['avg_sentence_length'] = (
                patterns['total_words'] / patterns['sentence_count'] 
                if patterns['sentence_count'] > 0 else 0
            )
            patterns['avg_sentiment'] = (
                sum(patterns['sentiment_scores']) / len(patterns['sentiment_scores'])
                if patterns['sentiment_scores'] else 0
            )
            
            # Get most common words (excluding stop words)
            patterns['top_words'] = [
                word for word, count in patterns['word_frequency'].most_common(20)
                if word not in self.stop_words
            ][:10]
        
        print(f"✅ Analyzed language patterns for {len(user_language_patterns)} users")
        
        return dict(user_language_patterns)
    
    def stage_4_interest_extraction(self, language_patterns: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
        """
        STAGE 4: INTEREST & TOPIC EXTRACTION
        Extract interests and topics from conversations
        """
        print("\n🎯 STAGE 4: INTEREST & TOPIC EXTRACTION")
        print("-" * 40)
        
        user_interests = {}
        
        # Interest keywords categories
        interest_categories = {
            'technology': ['computer', 'programming', 'code', 'software', 'app', 'tech', 'ai', 'data'],
            'education': ['study', 'learn', 'course', 'school', 'university', 'education', 'degree'],
            'health': ['health', 'fitness', 'exercise', 'medical', 'doctor', 'diet', 'wellness'],
            'business': ['business', 'work', 'job', 'career', 'company', 'entrepreneur', 'startup'],
            'relationships': ['relationship', 'family', 'friend', 'love', 'dating', 'marriage'],
            'travel': ['travel', 'trip', 'vacation', 'visit', 'country', 'city', 'tourism'],
            'entertainment': ['movie', 'music', 'game', 'book', 'art', 'entertainment', 'hobby'],
            'finance': ['money', 'finance', 'investment', 'budget', 'loan', 'bank', 'income']
        }
        
        for user_id, patterns in language_patterns.items():
            interests = []
            vocabulary = set(patterns['vocabulary'])
            
            # Check which categories match the user's vocabulary
            for category, keywords in interest_categories.items():
                matches = sum(1 for keyword in keywords if keyword in vocabulary)
                if matches >= 2:  # At least 2 keyword matches
                    interests.append(category)
            
            # Add top specific topics from their vocabulary
            specific_topics = [word for word in patterns['top_words'] 
                             if len(word) > 4 and word not in self.stop_words][:5]
            
            user_interests[user_id] = interests + specific_topics
            
            print(f"  👤 User {user_id}: {len(user_interests[user_id])} interests identified")
        
        print(f"✅ Extracted interests for {len(user_interests)} users")
        
        return user_interests
    
    def stage_5_behavioral_analysis(self) -> Dict[str, List[str]]:
        """
        STAGE 5: BEHAVIORAL TRAIT ANALYSIS
        Identify behavioral patterns and traits
        """
        print("\n🧩 STAGE 5: BEHAVIORAL TRAIT ANALYSIS")
        print("-" * 40)
        
        user_behaviors = {}
        
        # Behavioral indicators
        trait_indicators = {
            'inquisitive': lambda p: p.get('question_count', 0) > 5,
            'expressive': lambda p: p.get('exclamation_count', 0) > 3,
            'analytical': lambda p: p.get('avg_sentence_length', 0) > 15,
            'concise': lambda p: p.get('avg_sentence_length', 0) < 8,
            'engaged': lambda p: p.get('sentence_count', 0) > 20,
            'positive': lambda p: p.get('avg_sentiment', 0) > 0.1,
            'detail_oriented': lambda p: p.get('total_words', 0) > 500,
            'vocabulary_rich': lambda p: p.get('vocabulary_richness', 0) > 0.3
        }
        
        for user_id in self.raw_data:
            user_id = user_id['user_id']
            behaviors = []
            
            # Get user's language patterns
            user_messages = [m for m in self.conversation_data 
                           if m['user_id'] == user_id and m['speaker'] in ['user', 'human']]
            
            if not user_messages:
                continue
            
            # Calculate aggregate patterns
            patterns = {
                'question_count': sum(m['message'].count('?') for m in user_messages),
                'exclamation_count': sum(m['message'].count('!') for m in user_messages),
                'avg_sentence_length': np.mean([m['message_length'] for m in user_messages]),
                'sentence_count': len(user_messages),
                'total_words': sum(m['message_length'] for m in user_messages)
            }
            
            # Check which traits apply
            for trait, check_func in trait_indicators.items():
                if check_func(patterns):
                    behaviors.append(trait)
            
            user_behaviors[user_id] = behaviors
            print(f"  👤 User {user_id}: {len(behaviors)} behavioral traits identified")
        
        print(f"✅ Analyzed behaviors for {len(user_behaviors)} users")
        
        return user_behaviors
    
    def stage_6_communication_style(self) -> Dict[str, Dict[str, Any]]:
        """
        STAGE 6: COMMUNICATION STYLE PROFILING
        Determine communication style characteristics
        """
        print("\n💬 STAGE 6: COMMUNICATION STYLE PROFILING")
        print("-" * 40)
        
        communication_styles = {}
        
        for user_id in [u['user_id'] for u in self.raw_data]:
            user_messages = [m for m in self.conversation_data 
                           if m['user_id'] == user_id and m['speaker'] in ['user', 'human']]
            
            if not user_messages:
                continue
            
            # Analyze communication patterns
            all_text = " ".join([m['message'] for m in user_messages])
            
            style = {
                'formality': self._assess_formality(all_text),
                'directness': self._assess_directness(all_text),
                'emotional_expression': self._assess_emotional_expression(all_text),
                'message_length_preference': 'long' if np.mean([m['message_length'] for m in user_messages]) > 50 else 'short',
                'interaction_frequency': len(user_messages)
            }
            
            communication_styles[user_id] = style
            print(f"  👤 User {user_id}: Communication style profiled")
        
        print(f"✅ Profiled communication styles for {len(communication_styles)} users")
        
        return communication_styles
    
    def _assess_formality(self, text: str) -> str:
        """Assess formality level of text"""
        formal_indicators = ['please', 'thank you', 'kindly', 'regards', 'sincerely']
        informal_indicators = ['hey', 'yeah', 'ok', 'lol', 'haha', 'gonna', 'wanna']
        
        text_lower = text.lower()
        formal_count = sum(1 for word in formal_indicators if word in text_lower)
        informal_count = sum(1 for word in informal_indicators if word in text_lower)
        
        if formal_count > informal_count:
            return 'formal'
        elif informal_count > formal_count:
            return 'informal'
        else:
            return 'neutral'
    
    def _assess_directness(self, text: str) -> str:
        """Assess directness of communication"""
        questions = text.count('?')
        imperatives = len(re.findall(r'\b(please|help|show|give|tell|explain)\b', text.lower()))
        
        if questions > imperatives:
            return 'indirect'
        else:
            return 'direct'
    
    def _assess_emotional_expression(self, text: str) -> str:
        """Assess level of emotional expression"""
        emotion_indicators = text.count('!') + len(re.findall(r'[😀-🙏]', text))
        
        if emotion_indicators > 10:
            return 'high'
        elif emotion_indicators > 3:
            return 'moderate'
        else:
            return 'low'
    
    def stage_7_persona_synthesis(self, language_patterns: Dict, interests: Dict, 
                                  behaviors: Dict, styles: Dict) -> Dict[str, Persona]:
        """
        STAGE 7: PERSONA SYNTHESIS & INTEGRATION
        Combine all analyses into comprehensive personas
        """
        print("\n🎨 STAGE 7: PERSONA SYNTHESIS & INTEGRATION")
        print("-" * 40)
        
        personas = {}
        
        for user_data in self.raw_data:
            user_id = user_data['user_id']
            
            # Create persona
            persona = Persona(
                user_id=user_id,
                original_text=user_data['original_text'],
                demographics=user_data['demographics'],
                conversation_metrics=user_data['conversation_stats'],
                language_patterns={
                    'vocabulary_richness': language_patterns.get(user_id, {}).get('vocabulary_richness', 0),
                    'avg_sentence_length': language_patterns.get(user_id, {}).get('avg_sentence_length', 0),
                    'question_usage': language_patterns.get(user_id, {}).get('question_count', 0),
                    'exclamation_usage': language_patterns.get(user_id, {}).get('exclamation_count', 0),
                    'sentiment_polarity': language_patterns.get(user_id, {}).get('avg_sentiment', 0),
                    'top_words': language_patterns.get(user_id, {}).get('top_words', [])
                },
                interests=interests.get(user_id, []),
                behavioral_traits=behaviors.get(user_id, []),
                communication_style=styles.get(user_id, {})
            )
            
            # Generate evidence report
            persona.evidence_report = self._generate_evidence_report(persona)
            
            personas[user_id] = persona
            print(f"  ✅ Synthesized persona for User {user_id}")
        
        self.personas = personas
        print(f"\n✅ Created {len(personas)} comprehensive personas")
        
        return personas
    
    def _generate_evidence_report(self, persona: Persona) -> str:
        """Generate evidence-based report for persona"""
        report = f"""
# Evidence-Based Persona Report: User {persona.user_id}

## Demographics
- Conversation ID: {persona.demographics.get('conversation_id', 'N/A')}
- Language: {persona.demographics.get('language', 'Unknown')}

## Communication Metrics
- Conversation Length: {persona.conversation_metrics.get('conversation_length', 0)} characters
- User Turn Count: {persona.conversation_metrics.get('user_turn_count', 0)} turns
- Total Characters: {persona.conversation_metrics.get('total_characters', 0)}

## Language Patterns
- Vocabulary Richness: {persona.language_patterns.get('vocabulary_richness', 0):.2%}
- Average Sentence Length: {persona.language_patterns.get('avg_sentence_length', 0):.1f} words
- Question Usage: {persona.language_patterns.get('question_usage', 0)} questions
- Exclamation Usage: {persona.language_patterns.get('exclamation_usage', 0)} exclamations
- Sentiment Polarity: {persona.language_patterns.get('sentiment_polarity', 0):.2f}

## Communication Style
- Formality: {persona.communication_style.get('formality', 'Unknown')}
- Directness: {persona.communication_style.get('directness', 'Unknown')}
- Emotional Expression: {persona.communication_style.get('emotional_expression', 'Unknown')}
- Message Length Preference: {persona.communication_style.get('message_length_preference', 'Unknown')}

## Interests & Topics
{chr(10).join(['- ' + interest for interest in persona.interests])}

## Behavioral Traits
{chr(10).join(['- ' + trait for trait in persona.behavioral_traits])}

## Top Words Used
{', '.join(persona.language_patterns.get('top_words', []))}
"""
        return report
    
    def stage_8_export_individual_files(self, output_folder: str = "evidence_based_personas"):
        """
        STAGE 8: EXPORT INDIVIDUAL FILES
        Export each persona to separate JSON and MD files
        """
        print("\n💾 STAGE 8: EXPORTING INDIVIDUAL FILES")
        print("-" * 40)
        
        # Create output directory
        os.makedirs(output_folder, exist_ok=True)
        print(f"  📁 Created output folder: {output_folder}")
        
        for user_id, persona in self.personas.items():
            # Export JSON file
            json_filename = os.path.join(output_folder, f"user_{user_id}_persona.json")
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump(asdict(persona), f, indent=2, ensure_ascii=False)
            
            # Export MD file
            md_filename = os.path.join(output_folder, f"user_{user_id}_evidence_persona.md")
            with open(md_filename, 'w', encoding='utf-8') as f:
                f.write(persona.evidence_report)
            
            print(f"  ✅ Exported User {user_id}: JSON and MD files")
        
        print(f"\n✅ Exported {len(self.personas)} personas to {output_folder}/")
        print(f"  📄 {len(self.personas)} JSON files")
        print(f"  📄 {len(self.personas)} MD files")
    
    def stage_9_psychological_assessment_gpt4(self):
        """
        STAGE 9: PSYCHOLOGICAL ASSESSMENT WITH GPT-4
        Use OpenAI GPT-4 to perform psychological assessment
        """
        if not self.openai_client:
            print("\n⚠️  STAGE 9: SKIPPED - OpenAI API key not provided")
            return {}
        
        print("\n🧠 STAGE 9: PSYCHOLOGICAL ASSESSMENT WITH GPT-4")
        print("-" * 45)
        
        psychological_results = {}
        
        for user_id, persona in self.personas.items():
            print(f"  🎯 Assessing User {user_id} with GPT-4...")
            
            try:
                # Prepare prompt for GPT-4
                prompt = self._create_psychological_assessment_prompt(persona)
                
                # Call GPT-4
                response = self.openai_client.chat.completions.create(
                    model="gpt-4",  # Use "gpt-4-turbo" for faster/cheaper option
                    messages=[
                        {"role": "system", "content": "You are an expert psychologist analyzing user conversation patterns to assess personality traits based on the Big Five personality model."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=1000
                )
                
                # Parse response
                assessment = response.choices[0].message.content
                
                # Store assessment
                persona.psychological_profile = {
                    'gpt4_assessment': assessment,
                    'assessment_date': datetime.now().isoformat(),
                    'model_used': 'gpt-4'
                }
                
                psychological_results[user_id] = persona.psychological_profile
                
                print(f"  ✅ Assessment complete for User {user_id}")
                
            except Exception as e:
                print(f"  ❌ Error assessing User {user_id}: {e}")
                psychological_results[user_id] = {'error': str(e)}
        
        print(f"\n✅ Completed GPT-4 assessments for {len(psychological_results)} users")
        
        return psychological_results
    
    def _create_psychological_assessment_prompt(self, persona: Persona) -> str:
        """Create prompt for GPT-4 psychological assessment"""
        prompt = f"""
Analyze the following user persona and provide a psychological assessment based on the Big Five personality traits (OCEAN):
- Openness to Experience
- Conscientiousness
- Extraversion
- Agreeableness
- Neuroticism

USER PROFILE:
Behavioral Traits: {', '.join(persona.behavioral_traits)}
Interests: {', '.join(persona.interests)}
Communication Style: {persona.communication_style}
Language Patterns: Vocabulary richness {persona.language_patterns.get('vocabulary_richness', 0):.2%}, 
                   Sentiment {persona.language_patterns.get('sentiment_polarity', 0):.2f}

Please provide:
1. A score (1-5) for each Big Five trait
2. A brief explanation for each score based on the evidence
3. An overall personality summary (2-3 sentences)

Format your response as JSON with this structure:
{{
  "big_five_scores": {{
    "openness": score,
    "conscientiousness": score,
    "extraversion": score,
    "agreeableness": score,
    "neuroticism": score
  }},
  "explanations": {{
    "openness": "explanation",
    ...
  }},
  "summary": "overall summary"
}}
"""
        return prompt
    
    def run_complete_pipeline(self, csv_path: str = None, csv_data: List[Dict] = None, 
                            output_folder: str = "evidence_based_personas"):
        """
        Run the complete pipeline from data loading to export
        """
        print("\n" + "=" * 60)
        print("🚀 STARTING COMPLETE PERSONA GENERATION PIPELINE")
        print("=" * 60)
        
        # Stage 1: Load data
        self.stage_1_data_loading(csv_path=csv_path, csv_data=csv_data)
        
        # Stage 2: Parse conversations
        self.stage_2_conversation_parsing()
        
        # Stage 3: Analyze language
        language_patterns = self.stage_3_language_analysis()
        
        # Stage 4: Extract interests
        interests = self.stage_4_interest_extraction(language_patterns)
        
        # Stage 5: Analyze behaviors
        behaviors = self.stage_5_behavioral_analysis()
        
        # Stage 6: Profile communication styles
        styles = self.stage_6_communication_style()
        
        # Stage 7: Synthesize personas
        self.stage_7_persona_synthesis(language_patterns, interests, behaviors, styles)
        
        # Stage 8: Export individual files
        self.stage_8_export_individual_files(output_folder)
        
        # Stage 9: GPT-4 psychological assessment (if API key available)
        psychological_results = self.stage_9_psychological_assessment_gpt4()
        
        # Re-export with psychological assessments
        if psychological_results:
            self.stage_8_export_individual_files(output_folder)
        
        print("\n" + "=" * 60)
        print("🎉 PIPELINE COMPLETE!")
        print("=" * 60)
        print(f"✅ Generated personas for {len(self.personas)} users")
        print(f"✅ Files exported to: {output_folder}/")
        print(f"✅ Psychological assessments: {len(psychological_results)}")
        
        return self.personas


# Main execution
if __name__ == "__main__":
    print("🎬 PERSONA GENERATION PIPELINE")
    print("=" * 60)
    
    # ============================================================================
    # CONFIGURATION: SET YOUR OPENAI API KEY HERE
    # ============================================================================
    # Option 1: Set directly in code (NOT recommended for production)
    API_KEY = "your-openai-api-key-here"  # Replace with your actual API key
    
    # Option 2: Set as environment variable (Recommended)
    # On Windows: set OPENAI_API_KEY=your-api-key
    # On Linux/Mac: export OPENAI_API_KEY=your-api-key
    # Then leave API_KEY as None below
    # API_KEY = None  # Will use environment variable
    
    # Option 3: Load from .env file (requires python-dotenv)
    # from dotenv import load_dotenv
    # load_dotenv()
    # API_KEY = None  # Will use environment variable from .env file
    # ============================================================================
    
    # Initialize pipeline with API key
    pipeline = PersonaGenerationPipeline(openai_api_key=API_KEY)
    
    # Load and process data
    # Replace with your CSV file path
    csv_file_path = "filtered_sample_new.csv"
    
    # Run complete pipeline
    personas = pipeline.run_complete_pipeline(
        csv_path=csv_file_path,
        output_folder="evidence_based_personas"
    )
    
    print("\n📊 FINAL STATISTICS:")
    print(f"  Total Personas Generated: {len(personas)}")
    print(f"  Output Folder: evidence_based_personas/")
    print(f"  Files Per User: 2 (JSON + MD)")
    print("\n✅ Pipeline execution completed successfully!")
