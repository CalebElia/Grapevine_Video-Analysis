**Video Data Pipeline**   
*Draft Date: 4/28*  
---

*What’s the End Goal of Analyzing These Videos:* 

* **Process:** While official reports and other documentation can reveal “what” happened, they lack the ability to reveal the process behind those achievements. Our hypothesis is that videos from council meetings, committee meetings, and other discussion forums could hold valuable insights that help to explain “how” something was achieved, what obstacles they faced, and how they navigated those obstacles.   
* **Representation:** Analyzing these videos could provide insight into “who” is being included in the planning and execution process, and to what extent, and how those varied perspectives may impact official decision-making.   
* **Framing:** Video analysis may reveal how an idea was deliberatively framed or how the framing for a policy/program evolved throughout the process. Understanding the framing of a topic can also provide us with insight into stakeholder priorities, e.g. are they concerned more about the cost of the program or the environmental impacts?  
* **Deliberation:** How was consensus achieved on a specific topic? Who were the main coalition members and main detractors? What were their core positions on the topic? What was changed or compromised on to achieve a consensus?    
* **Timing or Environment:** Has the conversation matured enough to suggest a viable implementation environment? Specifically, do the regulatory, economic, and political conditions as well as governmental and public support, indicate a high probability of program success?

*Potential Analyses to Achieve These Goals:*

* **Entities Over Time (*What’s being talked about?)***  
  * Topic Chain: tracking a topic from first mention through subsequent conversations, correlated with any mentions of the topic in other sources, like identifying if the topic became a recognized program in official reports.  
  * Definitional Drift: By extracting how a speaker described or defined the entity in each conversation, we can track how the definition of an entity evolves over time. We could also see if there are varied descriptions offered by different speakers, representing different groups, and how those descriptions coalesce into a shared definition. Potential Example: *Does the SEU start as "a climate emergency intervention" (Meeting 1\) and slowly drift into being defined as "a grid reliability backup" (Meeting 10)? This signals how a policy's definition was compromised to survive the political process.*   
  * Framing Decisions: Similar to tracking “definitional drift”, we could also track how the narrative framing of an idea changes over time as a specific formulation finds more political resonance and becomes a fully institutionalized plan or program.   
  * Overall Frequency: We can track how often an entity is discussed over time, with the final statistic offering (e.g. rate of topic occurrence) a way to measure issue importance to the specific body. This would be very interesting to compare to the official reports, to see if frequent issues are similarly weighted in the reports or if the elongated process is sanitized or completely left out of official reporting.   
      
* **Speakers Over Time (*Who’s talking about it?)***   
  * Representation: What is the representational breakdown of different community groups and constituencies in these meetings and for each of the entities of interest? This could be counted overall, by meeting section, how many minutes they are given to speak, and/or by entity.  
  * Influence: When a constituency member speaks, how are they responded to in the moment and how does their perspective influence later discussions? We look at evidence or reasoning in final decision points, we can trace back to see who’s evidence/reasoning was cited.    
  * Opinion Shifts: Identify speaker’s opinions on specific topics across time, highlighting incidents of apparent change in opinion and looking for any stated reasons for that change of opinion. This would be really valuable if we can identify city officials changing their tune over time and crediting specific voices from the community for that change of opinion.    
  * Coalitional Networks: Compare across varied speakers to potentially reveal coalitions who may share core claims but provide different reasonings. The data could show where speakers share a stance on a specific topic (ex: Oppose DTE) but use different persuasive framing to make their case.   
      
* **Overall Flagging**  
  * In each video section, flag summary points as null or write one-sentence description for skimming across sections for relevant information:   
    * Speakers discuss funding the topic  
    * Speakers name specific barriers to the topic  
    * Speakers name coalition members involved on the topic  
    * Speakers name state or federal legislation that affects the topic   
    * Speakers explicitly make an agreement on the topic  
    * Stakeholders name reason for their support or opposition to the topic

*Structured Breakdown of Video Files into JSON:* 

* Top-Level Metadata  
* Video Sections (semantically determined w/ attached agenda as hint)  
  * Section Summary Metadata  
  * Speakers in Section  
  * Entities Discussed in Section  
  * Segment-by-Segment Breakdown

*Potential Example JSON Object*

```
{
  "video_metadata": {
    "source_id": "vid_youtube_10492A",
    "city_or_municipality": "Ann Arbor, MI",
    "governing_body": "Sustainability Commission",
    "body_description: "The Sustainability Commission was created by City Council in 2025, combining the Energy and Environmental Commissions. It is comprised of up to 15 members of the public appointed by City Council, and is tasked with advising City Council on sustainability and environmental policies and practices."
    "attendance": list names of attendees base on roll call  
    "video_title": "Regular Session - October 12, 2025",
    "published_date": "2025-10-13",
    "extracted_date": "2026-04-26",
    "meeting_summary": "Primary focus on the feasibility of the Sustainable Energy Utility (SEU) and Q3 budget reviews."
  },
  "meeting_sections": [
    {
      "section_id": "sec_02",
      "section_topic": "Sustainable Energy Utility (SEU) Proposal",
      "start_timestamp": "00:15:30",
      "end_timestamp": "01:10:45",
	"section_summary: "insert 2-3 sentence summary"
	"funding_discussed: "insert null or summary sentence"
      "barriers_named: "insert null or summary sentence"
      "coalition_named: "insert null or summary sentence"
	"legislation_named: "insert null or summary sentence"
	"agreement_reached: "insert null or summary sentence"
      "speakers_in_section": [
        {
          "speaker_id": "Jane_Doe_Comm",
          "inferred_role": "Commission Chair",
          "position_summary": "insert sentence",
          "framing_used": "Economic resilience and local job creation."
        },
        {
          "speaker_id": "John_Smith_DTE",
          "inferred_role": "Utility Lobbyist",
          "position_summary": "insert sentence",
          "framing_used": "Reliability risks and redundant infrastructure costs."
        }
      ],
      "entities_discussed": [
        {
          "entity_name": "Sustainable Energy Utility (SEU)",
          "entity_type": "Program/Policy",
          "definition_in_context": "A supplementary municipal utility focused on solar microgrids, distinct from full municipalization."
        },
        {
          "entity_name": "State Preemption Law 204",
          "entity_type": "Administrative Barrier",
          "definition_in_context": "State law that restricts how municipalities can distribute generated power across property lines."
        }
      ],
      "segment_breakdown": [
        {
          "segment_id": "seg_045",
          "speaker_id": "Jane_Doe_Comm",
          "start_timestamp": "00:18:10",
          "end_timestamp": "00:19:45",
          "verbatim_text": "If we wait for full municipalization, we'll be waiting a decade. The SEU allows us to start building microgrids tomorrow, funded entirely by municipal green bonds, bypassing the state's restriction on crossing property lines.",
          "audio_visual_context": {
            "tone": "Urgent, Persuasive",
            "demeanor": "Direct eye contact, gesturing with hands"
          },
          "argumentation": {
            "core_claim": "The SEU is the fastest path to decarbonization because it avoids state-level legal battles.",
            "stance_on_topic": "Support",
            "evidence_provided": "Timeline comparison between SEU deployment and full municipalization legal timelines."
          },
        },
        {
          "segment_id": "seg_046",
          "speaker_id": "John_Smith_DTE",
          "start_timestamp": "00:19:50",
          "end_timestamp": "00:21:10",
          "verbatim_text": "We urge the commission to reconsider. Duplicating the grid will cost taxpayers millions and introduce severe reliability issues during winter peak hours.",
          "audio_visual_context": {
            "tone": "Cautious, Warning",
            "demeanor": "Reading from prepared notes"
          },
          "argumentation": {
            "core_claim": "The SEU will be too expensive and threatens grid reliability.",
            "stance_on_topic": "Oppose",
            "evidence_provided": "Claims regarding taxpayer burden and winter peak stress, though no specific data cited."
          },
      ]
    }
  ]
}
```

