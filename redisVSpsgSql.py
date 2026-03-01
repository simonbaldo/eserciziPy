import redis
import psycopg2
import json

# Configurazione connessioni (usa i nomi dei container o localhost)
# Se lanci lo script dal PC verso i container, usa 'localhost'
REDIS_CONF = {'host': 'localhost', 'port': 6379, 'db': 0}
PG_CONF = {
    'dbname': 'simone_database',
    'user': 'simone',
    'password': 'simone',
    'host': 'localhost'
}

def get_user_data(user_id):
    # 1. Tenta di leggere da Redis
    r = redis.Redis(**REDIS_CONF)
    cached_user = r.get(f"user:{user_id}")

    if cached_user:
        print("--- DATO PRESO DA REDIS (Cache Hit) ---")
        return json.loads(cached_user)

    # 2. Se non c'è, interroga PostgreSQL
    print("--- DATO PRESO DA POSTGRESQL (Cache Miss) ---")
    conn = psycopg2.connect(**PG_CONF)
    cur = conn.cursor()
    
    cur.execute("SELECT id, nome, email FROM utenti WHERE id = %s", (user_id,))
    user = cur.fetchone()
    
    cur.close()
    conn.close()

    if user:
        user_data = {"id": user[0], "nome": user[1], "email": user[2]}
        
        # 3. Salva in Redis per il futuro (scade tra 1 ora)
        r.setex(f"user:{user_id}", 3600, json.dumps(user_data))
        return user_data
    
    return None

# Esempio di utilizzo
if __name__ == "__main__":
    uid = 1
    print(get_user_data(uid))
