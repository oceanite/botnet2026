import matplotlib.pyplot as plt
from collections import defaultdict

# Data ranking dari berbagai metode
rankings = {
    'skb_chi2': ['SrcBytes', 'TotBytes', 'Sport', 'Dport', 'TotPkts', 'State', 'Dur', 'tcp', 'Dir', 'udp', 'icmp', 'igmp', 'rtp', 'rtcp', 'arp', 'ipv6-icmp', 'ipx/spx', 'ipv6', 'pim', 'udt', 'esp', 'rarp', 'unas', 'llc', 'gre', 'rsvp', 'ipnip'], 
    'skb_af': ['State', 'tcp', 'udp', 'Dir', 'Sport', 'Dport', 'SrcBytes', 'Dur', 'icmp', 'TotBytes', 'TotPkts', 'igmp', 'rtp', 'rtcp', 'arp', 'ipv6-icmp', 'ipx/spx', 'ipv6', 'pim', 'udt', 'esp', 'rarp', 'unas', 'llc', 'gre', 'rsvp', 'ipnip'], 
    'skb_mi': ['Dur', 'TotBytes', 'Dport', 'Sport', 'SrcBytes', 'State', 'TotPkts', 'Dir', 'udp', 'tcp', 'icmp', 'arp', 'rtcp', 'ipv6-icmp', 'rarp', 'pim', 'gre', 'igmp', 'llc', 'ipnip', 'udt', 'rsvp', 'esp', 'ipv6', 'rtp', 'unas', 'ipx/spx'], 
    'vt': ['TotBytes', 'SrcBytes', 'Dport', 'Sport', 'TotPkts', 'Dur', 'State', 'Dir', 'udp', 'tcp', 'icmp', 'igmp', 'rtp', 'rtcp', 'arp', 'ipv6-icmp', 'ipx/spx', 'ipv6', 'pim', 'udt', 'esp', 'rarp', 'unas', 'llc', 'gre', 'rsvp', 'ipnip'], 
    'be': ['Dport', 'Sport', 'SrcBytes', 'TotBytes', 'Dur', 'State', 'tcp', 'TotPkts', 'Dir', 'udp', 'rarp', 'ipx/spx', 'rtcp', 'igmp', 'ipnip', 'unas', 'gre', 'pim', 'rtp', 'ipv6', 'llc', 'icmp', 'esp', 'ipv6-icmp', 'arp', 'rsvp', 'udt'], 
    'rfe': ['TotBytes', 'Dport', 'Sport', 'State', 'SrcBytes', 'Dur', 'tcp', 'TotPkts', 'Dir', 'udp', 'llc', 'rtp', 'ipv6', 'rarp', 'ipx/spx', 'rtcp', 'igmp', 'ipnip', 'unas', 'gre', 'pim', 'esp', 'icmp', 'ipv6-icmp', 'arp', 'udt', 'rsvp'], 
    'sfm_tb': ['Sport', 'Dport', 'TotBytes', 'SrcBytes', 'Dur', 'State', 'TotPkts', 'tcp', 'udp', 'Dir', 'icmp', 'igmp', 'rtp', 'rtcp', 'arp', 'ipv6-icmp', 'ipx/spx', 'esp', 'pim', 'ipv6', 'udt', 'llc', 'rarp', 'gre', 'unas', 'rsvp', 'ipnip']
}

# Menghitung skor Borda untuk setiap fitur
borda_scores = defaultdict(int)
n_methods = len(rankings)

for ranking in rankings.values():
    for position, feature in enumerate(ranking):
        borda_scores[feature] += (len(ranking) - position)  # Skor dihitung berdasarkan posisi ranking

# Mengurutkan fitur berdasarkan skor tertinggi
sorted_features = sorted(borda_scores.items(), key=lambda x: x[1], reverse=True)

# Memisahkan fitur dan skor untuk plotting
features, scores = zip(*sorted_features)

# Visualisasi hasil dengan bar chart
plt.figure(figsize=(10, 6))
plt.barh(features[::-1], scores[::-1], color='skyblue')  # Dibalik agar ranking tertinggi di atas
# plt.xlabel("Skor Borda")
plt.xlabel("Borda score")
# plt.ylabel("Fitur")
plt.ylabel("Feature")
plt.title("Rank Aggregation using Borda Count")
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()
