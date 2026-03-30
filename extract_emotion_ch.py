import joblib
import pandas as pd
import numpy as np
import jieba

# ============================== Category ==============================
baidu_emotions = ['angry', 'disgusting', 'fearful',
                  'happy', 'sad', 'neutral', 'pessimistic', 'optimistic']
baidu_emotions.sort()

baidu_emotions_2_index = dict(
    zip(baidu_emotions, [i for i in range(len(baidu_emotions))]))


def baidu_arr(emotions_dict=None):
    arr = np.zeros(len(baidu_emotions))

    if emotions_dict is None:
        return arr

    for k, v in emotions_dict.items():
        # like -> happy
        if k == 'like':
            arr[baidu_emotions_2_index['happy']] += v
        else:
            arr[baidu_emotions_2_index[k]] += v

    return arr

# ============================== Lexicon and Intensity ==============================


# load negation words
negation_words = []
with open('resources/Chinese/others/negative/negationWords.txt', 'r',encoding='utf-8') as src:
    lines = src.readlines()
    for line in lines:
        negation_words.append(line.strip())


# load degree words
how_words_dict = dict()
with open('resources/Chinese/HowNet/intensifierWords.txt', 'r',encoding='utf-8') as src:
    lines = src.readlines()
    for line in lines:
        how_word = line.strip().split()
        how_words_dict[' '.join(how_word[:-1])] = float(how_word[-1])



# negation value and degree value
def get_not_and_how_value(cut_words, i, windows):
    not_cnt = 0
    how_v = 1

    left = 0 if (i - windows) < 0 else (i - windows)
    window_text = ' '.join(cut_words[left:i])

    for w in negation_words:
        if w in window_text:
            not_cnt += 1
    for w in how_words_dict.keys():
        if w in window_text:
            how_v *= how_words_dict[w]

    # for w in cut_words[left:i]:
    #     if w in negation_words:
    #         not_cnt += 1
    #     if w in how_words_dict:
    #         how_v *= how_words_dict[w]

    return (-1) ** not_cnt, how_v


_, words2array = joblib.load(
    'resources/Chinese/dalian/preprocess/words2array_27351.pkl')



def dalianligong_arr(cut_words, windows=2):
    arr = np.zeros(29)
    #七大类＋21小类，例如“震惊”，恐惧类，强度为9，极性为0
    #1-21为下述分类，后续22，23为强度和极性，由于一个词最多有四个类别，所以重复四次
    #['愤怒','悲伤','恐惧','憎恶','烦闷','羞','疚','慌','失望','妒忌','怀疑','贬责','快乐','喜爱','惊奇','尊敬','安心','思','相信','赞扬','祝愿'])

    for i, word in enumerate(cut_words):
        if word in words2array:
            not_v, how_v = get_not_and_how_value(cut_words, i, windows)
            arr += not_v * how_v * words2array[word]

    return arr

# ============================== Sentiment Scores ==============================


boson_words_dict = dict()
with open('resources/Chinese/BosonNLP/BosonNLP_sentiment_score.txt', 'r',encoding='utf-8') as src:
    lines = src.readlines()
    for line in lines:
        boson_word = line.strip().split()
        if len(boson_word) != 2:
            # print(line)
            continue
        else:
            boson_words_dict[boson_word[0]] = float(boson_word[1])



def boson_value(cut_words, windows=2):
    value = 0
    #在BosonNLP_sentiment_score.txt中每个单词给个强度分数，综合为句子的情感分数

    for i, word in enumerate(cut_words):
        if word in boson_words_dict:
            not_v, how_v = get_not_and_how_value(cut_words, i, windows)
            value += not_v * how_v * boson_words_dict[word]

    return value

# ============================== Auxilary Features ==============================


# Emoticon
emoticon_df = pd.read_csv(
    'resources/Chinese/others/emoticon/emoticon.csv')
emoticons = emoticon_df['emoticon'].tolist()
emoticon_types = list(set(emoticon_df['label'].tolist()))
emoticon_types.sort()
emoticon2label = dict(
    zip(emoticon_df['emoticon'].tolist(), emoticon_df['label'].tolist()))
emoticon2index = dict(
    zip(emoticon_types, [i for i in range(len(emoticon_types))]))



def emoticon_arr(text, cut_words):
    arr = np.zeros(len(emoticon_types))

    if len(cut_words) == 0:
        return arr

    for i, emoticon in enumerate(emoticons):
        if emoticon in text:
            arr[emoticon2index[emoticon2label[emoticon]]
                ] += text.count(emoticon)

    return arr / len(cut_words)


# Punctuation
def symbols_count(text):
    excl = (text.count('!') + text.count('！')) / len(text)
    ques = (text.count('?') + text.count('？')) / len(text)
    comma = (text.count(',') + text.count('，')) / len(text)
    dot = (text.count('.') + text.count('。')) / len(text)
    ellip = (text.count('..') + text.count('。。')) / len(text)

    return excl, ques, comma, dot, ellip


# Sentimental Words
def init_words(file):
    with open(file, 'r', encoding='utf-8') as src:
        words = src.readlines()
        words = [l.strip() for l in words]
    # print('File: {}, Words_sz = {}'.format(file.split('/')[-1], len(words)))
    return list(set(words))


pos_words = init_words('resources/Chinese/HowNet/zhengqing.txt')
pos_words += init_words('resources/Chinese/HowNet/zhengping.txt')
neg_words = init_words('resources/Chinese/HowNet/fuqing.txt')
neg_words += init_words('resources/Chinese/HowNet/fuping.txt')

pos_words = set(pos_words)
neg_words = set(neg_words)



def sentiment_words_count(cut_words):
    if len(cut_words) == 0:
        return [0, 0, 0, 0]

    # positive and negative words
    sentiment = []
    for words in [pos_words, neg_words]:
        c = 0
        for word in words:
            if word in cut_words:
                # print(word)
                c += 1
        sentiment.append(c)
    sentiment = [c / len(cut_words) for c in sentiment]

    # degree words
    degree = 0
    for word in how_words_dict:
        if word in cut_words:
            # print(word)
            degree += how_words_dict[word]

    # negation words
    negation = 0
    for word in negation_words:
        negation += cut_words.count(word)
    negation /= len(cut_words)

    sentiment += [degree, negation]

    return sentiment


# Personal Pronoun
first_pronoun = init_words(
    'resources/Chinese/others/pronoun/1-personal-pronoun.txt')
second_pronoun = init_words(
    'resources/Chinese/others/pronoun/2-personal-pronoun.txt')
third_pronoun = init_words(
    'resources/Chinese/others/pronoun/3-personal-pronoun.txt')
pronoun_words = [first_pronoun, second_pronoun, third_pronoun]


def pronoun_count(cut_words):
    if len(cut_words) == 0:
        return [0, 0, 0]

    pronoun = []
    for words in pronoun_words:
        c = 0
        for word in words:
            c += cut_words.count(word)
        pronoun.append(c)

    return [c / len(cut_words) for c in pronoun]


# Auxilary Features
def auxilary_features(text, cut_words):
    arr = np.zeros(17)

    arr[:5] = emoticon_arr(text, cut_words)
    arr[5:10] = symbols_count(text)
    arr[10:14] = sentiment_words_count(cut_words)
    arr[14:17] = pronoun_count(cut_words)

    return arr


# ============================== Main ==============================

def cut_words_from_text(text):
    return list(jieba.cut(text))


def extract_publisher_emotion(content, content_words):
    text, cut_words = content, content_words
    arr = np.zeros(48)

    arr[:29] = dalianligong_arr(cut_words)
    arr[29:30] = boson_value(cut_words)
    arr[30:47] = auxilary_features(text, cut_words)



    return arr




def extract_dual_emotion(piece, COMMENTS=100):

    publisher_emotion = extract_publisher_emotion(piece['content'], piece['content_words'])

    return publisher_emotion

    #mean_arr, max_arr, social_emotion = extract_social_emotion(
    #    piece['comments'], piece['comments_words'], piece['comments100_emotions_mean_pooling'], piece['comments100_emotions_max_pooling'])
    #emotion_gap = np.concatenate(
    #    [publisher_emotion - mean_arr, publisher_emotion - max_arr])

    #dual_emotion = np.concatenate(
    #    [publisher_emotion, social_emotion, emotion_gap])
    #return dual_emotion
