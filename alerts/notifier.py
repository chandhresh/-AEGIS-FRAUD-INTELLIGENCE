# notifier.py - send simple Telegram message (requires TELEGRAM_BOT_TOKEN and CHAT_ID env vars)
import os, requests
TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
CHAT = os.getenv('TELEGRAM_CHAT_ID')
def send_telegram(text):
    if not TOKEN or not CHAT:
        print('Telegram not configured.')
        return
    url = f'https://api.telegram.org/bot{TOKEN}/sendMessage'
    requests.post(url, json={'chat_id':CHAT, 'text':text})
if __name__=='__main__':
    send_telegram('Test from Aegis notifier')
