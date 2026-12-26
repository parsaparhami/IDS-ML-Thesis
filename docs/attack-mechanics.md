\# Attack mechanics table (artefact criterion iii)



\*\*Written:\*\* 2026-12-26. \*\*Status:\*\* committed before criterion (iii) is applied to the eight criterion-(i) candidates.



\*\*Disclosure:\*\* this table was drafted after the candidates were known. To limit bias, every attack family is described with the same procedure (mechanism, then feature groups), the groups below are fixed for all rows, and no entry is tailored to an individual feature. It is not changed after criterion (iii) is applied.



\## 1. Feature groups (the 66 model features)



| Group | Members |

|---|---|

| G1 Duration | Flow Duration |

| G2 Packet counts | Total Fwd Packets, Total Backward Packets, Subflow Fwd Packets, Subflow Bwd Packets, act\_data\_pkt\_fwd |

| G3 Byte volume | Total Length of Fwd Packets, Total Length of Bwd Packets, Subflow Fwd Bytes, Subflow Bwd Bytes |

| G4 Packet-size statistics | Fwd and Bwd Packet Length Max, Min, Mean, Std; Min Packet Length; Max Packet Length; Packet Length Mean, Std, Variance; Average Packet Size; Avg Fwd Segment Size; Avg Bwd Segment Size |

| G5 Rates | Flow Bytes/s, Flow Packets/s, Fwd Packets/s, Bwd Packets/s |

| G6 Inter-arrival times | Flow IAT Mean, Std, Max, Min; Fwd IAT Total, Mean, Std, Max, Min; Bwd IAT Total, Mean, Std, Max, Min |

| G7 TCP flags | FIN, SYN, RST, PSH, ACK, URG, ECE Flag Count; Fwd PSH Flags |

| G8 Header sizes | Fwd Header Length, Bwd Header Length, min\_seg\_size\_forward |

| G9 TCP window | Init\_Win\_bytes\_forward, Init\_Win\_bytes\_backward |

| G10 Active and idle times | Active Mean, Std, Max, Min; Idle Mean, Std, Max, Min |

| G11 Direction ratio | Down/Up Ratio |



Destination Port is not among the 66 features; it has its own rule (Amendments 2 and 6).



\## 2. Table



| # | Attack family | Mechanism | Groups it should move |

|---|---|---|---|

| 1 | FTP-Patator | Password guessing on FTP: many short TCP connections to port 21 (or several guesses per connection), each with the greeting, a USER/PASS exchange and an error reply; attempts are near-identical and tool-paced. | G1 short and similar; G2, G3 few and constant; G4 small payloads with low spread; G5; G6 regular pacing; G7 flag pattern of short sessions; G11 |

| 2 | SSH-Patator | Password guessing on SSH (port 22): banner and key-exchange handshake plus authentication attempts of consistent size. | G1; G2; G3; G4 (key-exchange packets set the maximum); G6; G7; G9 (client TCP stack of the tool); G11 |

| 3 | DoS Hulk | HTTP GET flood with unique URLs to port 80: many requests at a high rate from one source, answered by the server. | G1; G2; G3 (response volume); G4 (responses larger than requests); G5 high rates; G6 short gaps; G7 PSH/ACK; G11 |

| 4 | DoS GoldenEye | HTTP flood with keep-alive connections and randomized headers; connections are reused for several requests. | G1 longer flows; G3; G4 (variable request sizes); G5; G6; G7 |

| 5 | DoS slowloris | Opens many connections and sends valid but incomplete HTTP requests, adding a header line at regular intervals to keep them open. | G1 long; G2 few packets; G3 tiny; G4 small regular fragments; G5 very low; G6 long regular gaps; G10 long idle periods, short bursts |

| 6 | DoS Slowhttptest | Slow headers (like slowloris), slow body (R-U-Dead-Yet) or slow read (the client advertises a small TCP window and reads the reply slowly). | G1; G2; G3; G4; G5; G6; G9 (small window in slow-read mode); G10 |

| 7 | DDoS (LOIC) | Flood of HTTP requests from several machines: very high rate, many near-identical flows. | G1; G2; G3; G4 (identical request sizes); G5; G6 short gaps |

| 8 | PortScan (Nmap) | One source probes many destination ports of one target with many scan types; each probe is a flow of 1-2 packets per direction without payload (SYN, then SYN-ACK or RST); some probes use unusual flag combinations (FIN, NULL, Xmas). Destination ports vary widely. | G1 very short; G2 1-2 packets; G3 zero or header-only; G4 zero-length payloads (all length statistics near zero); G5 high; G6; G7 scan-specific flag counts; G8 header-only sizes; G9 scanner-specific fixed window values; G11 |

| 9 | Bot (Ares) | Python botnet that polls its command-and-control web server at regular intervals over HTTP and exchanges commands, shell output, files, screenshots and key logs. | G6 regular check-in rhythm; G10 idle gaps between polls; G4 small consistent poll messages; G3 larger for file transfers; G1; G2 |

| 10 | Web attack: brute force | Automated login guessing against the web application on port 80: many similar HTTP requests with login parameters and similar replies. | G1; G2; G3; G4 (request size set by the parameters); G6 automation pacing |

| 11 | Web attack: XSS | Requests carrying script payloads in parameters: longer and more variable request payloads, reflected content in replies. Weak signal at flow level. | G2; G3; G4 |

| 12 | Web attack: SQL injection | Requests carrying SQL strings in parameters; very few flows. | G3; G4 |

| 13 | Infiltration | Exploit delivered through a malicious file download on a victim machine, followed by a persistent backdoor session and an internal port scan from the victim. Three kinds of flow: file transfer, backdoor session, scan probes. | transfer: G1 long, G3 large backward volume, G4 large backward packets, G11 high down/up ratio; backdoor: G1 long, G5 low, G6 and G10 idle gaps; scan: as row 8 |

| 14 | Heartbleed | One long-lived TLS connection to port 444 in which malformed heartbeat requests each return up to about 64 KB of server memory. | G1 very long; G3 large backward volume; G4 backward packets near maximum size, small forward packets; G6 regular request rhythm; G11 high down/up ratio |



Benign traffic (web, streaming, SSH, FTP, email and other background protocols) is heterogeneous and has no single mechanism; it is not a row.



\*\*Destination Port:\*\* predicted by FTP-Patator (21), SSH-Patator (22), the HTTP floods and the web attacks (80), Heartbleed (444), and PortScan (many ports).



\## 3. Rule for criterion (iii)



A candidate feature is mechanism-predicted if its group is listed for at least one attack family in section 2. Criterion (iii) ("no documented mechanism predicts its relevance") holds only if the feature's group is listed for no attack family. For each candidate the families that list its group are reported. The rule is applied as written, and entries are not added or removed after it is applied.



\## 4. Limitations



\- Group-level entries are coarse; most features will be mechanism-predicted. "No feature qualifies as an artefact" is a legitimate outcome and is reported as such.

\- Mechanism descriptions are based on how each tool works and on the scenario descriptions of the CIC-IDS2017 page (schedule, tools); they still need citations from the tool documentation and a check against packet captures of the dataset.

\- Heartbleed (11 flows), SQL injection (21) and Infiltration (36) rarely influence a fitted model; a match that comes only from such a family is noted when reported.



\## 5. Sources



CIC-IDS2017 dataset page (scenarios, tools, days); Sharafaldin, Lashkari and Ghorbani (2018); CICFlowMeter feature definitions; documentation of Patator, Hulk, GoldenEye, Slowloris, Slowhttptest, LOIC, Nmap, Ares and Heartleech (to be cited in the thesis).

